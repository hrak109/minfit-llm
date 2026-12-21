"""Optional lightweight ONNX INT8 complexity router with temperature scaling calibration.

Predicts P(local_student_passes | prompt) in <10ms on CPU so developers who want hybrid
local+cloud routing can offload easy prompts locally and escalate hard prompts automatically.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from minfit_llm.eval.leakage import normalize_text


@dataclass
class RouterMetrics:
    temperature: float
    ece_before: float
    ece_after: float
    brier_after: float
    recommended_threshold: float
    estimated_local_offload_pct: float
    estimated_e2e_quality_pct: float
    onnx_path: str
    router_p95_ms: float


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(labels[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 4)


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float]:
    """Grid-search temperature T > 0 minimizing binary cross-entropy NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    raw_probs = _sigmoid(logits)
    ece_before = compute_ece(raw_probs, labels)

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.25, 5.0, 96):
        p = np.clip(_sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    cal_probs = _sigmoid(logits / best_t)
    ece_after = compute_ece(cal_probs, labels)
    brier_after = round(float(np.mean((cal_probs - labels) ** 2)), 4)
    return round(best_t, 4), ece_before, ece_after, brier_after


def sweep_routing_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_e2e_quality_pct: float = 98.0,
    *,
    cloud_quality_pct: float = 100.0,
) -> tuple[float, float, float]:
    """Find lowest threshold maximizing local offload while meeting target E2E quality."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(labels)
    if n == 0:
        return 0.5, 0.0, round(float(cloud_quality_pct), 2)

    cloud_rate = max(0.0, min(1.0, float(cloud_quality_pct) / 100.0))
    best_tau, best_offload, best_e2e = 0.99, 0.0, round(100.0 * cloud_rate, 2)
    for tau in np.linspace(0.05, 0.99, 95):
        local_mask = probs >= tau
        local_correct = float(np.sum(labels[local_mask]))
        cloud_count = float(np.sum(~local_mask))
        e2e_pct = 100.0 * (local_correct + cloud_count * cloud_rate) / n
        offload_pct = 100.0 * float(np.sum(local_mask)) / n
        if e2e_pct >= target_e2e_quality_pct and offload_pct >= best_offload:
            best_tau = round(float(tau), 3)
            best_offload = round(offload_pct, 2)
            best_e2e = round(e2e_pct, 2)
    return best_tau, best_offload, best_e2e


def grouped_router_split(
    prompts: list[str],
    ys: np.ndarray,
    seed: int = 42,
    train_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Split router indices grouped by canonical prompt so duplicates never leak into calibration/val."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for idx, p in enumerate(prompts):
        gk = normalize_text(p, strip_timestamps=True) or f"__empty_{idx}"
        groups.setdefault(gk, []).append(idx)

    group_keys = list(groups.keys())
    if len(group_keys) >= 4:
        pos_groups = [gk for gk in group_keys if float(np.mean(ys[groups[gk]])) >= 0.5]
        neg_groups = [gk for gk in group_keys if float(np.mean(ys[groups[gk]])) < 0.5]
        if len(pos_groups) >= 2 and len(neg_groups) >= 2:
            rng.shuffle(pos_groups)
            rng.shuffle(neg_groups)
            p_cut = max(1, min(len(pos_groups) - 1, int(train_ratio * len(pos_groups))))
            n_cut = max(1, min(len(neg_groups) - 1, int(train_ratio * len(neg_groups))))
            tr_groups = pos_groups[:p_cut] + neg_groups[:n_cut]
            va_groups = pos_groups[p_cut:] + neg_groups[n_cut:]
        else:
            rng.shuffle(group_keys)
            cut = max(1, min(len(group_keys) - 1, int(train_ratio * len(group_keys))))
            tr_groups = group_keys[:cut]
            va_groups = group_keys[cut:]
        tr_idx = np.array([i for gk in tr_groups for i in groups[gk]], dtype=np.int64)
        va_idx = np.array([i for gk in va_groups for i in groups[gk]], dtype=np.int64)
        return rng.permutation(tr_idx), rng.permutation(va_idx)

    pos_idx = rng.permutation(np.flatnonzero(ys == 1))
    neg_idx = rng.permutation(np.flatnonzero(ys == 0))
    if len(pos_idx) >= 5 and len(neg_idx) >= 5:
        p_split = max(1, min(len(pos_idx) - 1, int(train_ratio * len(pos_idx))))
        n_split = max(1, min(len(neg_idx) - 1, int(train_ratio * len(neg_idx))))
        tr_idx = rng.permutation(np.concatenate([pos_idx[:p_split], neg_idx[:n_split]]))
        va_idx = rng.permutation(np.concatenate([pos_idx[p_split:], neg_idx[n_split:]]))
        return tr_idx, va_idx
    idx = rng.permutation(len(ys))
    split = max(1, int(train_ratio * len(ys)))
    return idx[:split], idx[split:] if split < len(idx) else idx[:split]


def format_router_input(
    category: str,
    prompt: str,
    system_prompt: str | None = None,
    num_history_turns: int = 0,
) -> str:
    parts = [f"[cat:{category}]"]
    if system_prompt:
        header = next((ln.strip() for ln in system_prompt.splitlines() if ln.strip()), "")
        if header:
            parts.append(f"[sys:{header[:120]}]")
    if num_history_turns > 0:
        parts.append(f"[turns:{num_history_turns}]")
    parts.append(prompt.strip())
    return " ".join(parts)


def train_and_export_router(
    labels_jsonl: Path,
    out_dir: Path,
    encoder_name: str = "distilbert-base-multilingual-cased",
    max_length: int = 128,
    target_e2e_quality_pct: float = 98.0,
    epochs: int = 6,
    seed: int = 42,
    cloud_quality_pct: float = 100.0,
) -> RouterMetrics:
    """Train a binary encoder router, export INT8 ONNX, and calibrate on quantized logits."""
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = [json.loads(line) for line in labels_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r.get("router_input") or format_router_input(r.get("category", "general"), r["prompt"]) for r in rows]
    prompts = [str(r.get("prompt") or "") for r in rows]
    ys = np.array([int(r["label"]) for r in rows], dtype=np.int64)

    tr_idx, va_idx = grouped_router_split(prompts, ys, seed=seed, train_ratio=0.8)

    if hasattr(torch, "manual_seed"):
        torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModelForSequenceClassification.from_pretrained(encoder_name, num_labels=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class _DS(Dataset):
        def __init__(self, indices):
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            k = self.indices[i]
            return texts[k], float(ys[k])

    def _collate(batch):
        b_texts = [b[0] for b in batch]
        b_y = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        enc = tokenizer(b_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return enc, b_y

    batch_size = 16 if len(tr_idx) <= 2000 else 32
    tr_loader = DataLoader(_DS(tr_idx), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    va_loader = DataLoader(_DS(va_idx), batch_size=64, shuffle=False, collate_fn=_collate)

    optim = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    n_pos = int(np.sum(ys[tr_idx] == 1))
    n_neg = int(np.sum(ys[tr_idx] == 0))
    bce_kwargs: dict[str, Any] = {}
    if (
        n_pos > 0
        and n_neg > 0
        and (max(n_pos, n_neg) / min(n_pos, n_neg)) >= 3.0
        and "pos_weight" in inspect.signature(torch.nn.BCEWithLogitsLoss).parameters
    ):
        pw = float(max(0.2, min(5.0, n_neg / n_pos)))
        bce_kwargs["pos_weight"] = torch.tensor([pw], dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(**bce_kwargs)

    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    for _ in range(max(1, epochs)):
        model.train()
        for enc, b_y in tr_loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            b_y = b_y.to(device)
            optim.zero_grad()
            logits = model(**enc).logits.reshape(-1)
            loss = loss_fn(logits, b_y)
            loss.backward()
            optim.step()

        model.eval()
        va_logits_ep, va_labels_ep = [], []
        with torch.no_grad():
            for enc, b_y in va_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                logits = model(**enc).logits.reshape(-1).cpu().numpy()
                va_logits_ep.append(logits)
                va_labels_ep.append(b_y.numpy())
        ep_logits = np.concatenate(va_logits_ep)
        ep_labels = np.concatenate(va_labels_ep)
        ep_probs = np.clip(_sigmoid(ep_logits), 1e-7, 1.0 - 1e-7)
        val_bce = -float(np.mean(ep_labels * np.log(ep_probs) + (1.0 - ep_labels) * np.log(1.0 - ep_probs)))
        if val_bce < best_val_loss and hasattr(model, "state_dict"):
            best_val_loss = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None and hasattr(model, "load_state_dict"):
        model.load_state_dict(best_state)

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))
    fp32_path = out_dir / "router_fp32.onnx"
    int8_path = out_dir / "router_int8.onnx"

    model.to("cpu").eval()
    dummy = tokenizer(["sample prompt"], padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        "opset_version": 14,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        **export_kwargs,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    with contextlib.suppress(OSError):
        fp32_path.unlink()

    # Calibrate temperature & threshold on the quantized INT8 ONNX model directly (zero FP32->INT8 drift)
    sess_kwargs: dict[str, Any] = {"providers": ["CPUExecutionProvider"]}
    if hasattr(ort, "SessionOptions"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        sess_kwargs["sess_options"] = opts
    sess = ort.InferenceSession(str(int8_path), **sess_kwargs)

    va_texts = [texts[int(i)] for i in va_idx]
    va_labels = np.array([float(ys[int(i)]) for i in va_idx], dtype=np.float64)
    va_logits_list: list[np.ndarray] = []
    for start in range(0, len(va_texts), 64):
        chunk = va_texts[start : start + 64]
        enc_np = tokenizer(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="np")
        feed_va = {
            "input_ids": np.asarray(enc_np["input_ids"], dtype=np.int64),
            "attention_mask": np.asarray(enc_np["attention_mask"], dtype=np.int64),
        }
        out_logits = sess.run(None, feed_va)[0]
        va_logits_list.append(np.asarray(out_logits, dtype=np.float64).reshape(-1))

    va_logits = np.concatenate(va_logits_list)
    temp, ece_before, ece_after, brier_after = calibrate_temperature(va_logits, va_labels)
    cal_probs = _sigmoid(va_logits / temp)
    tau, offload_pct, e2e_pct = sweep_routing_threshold(
        cal_probs,
        va_labels,
        target_e2e_quality_pct,
        cloud_quality_pct=cloud_quality_pct,
    )

    # Benchmark CPU P95 latency
    lat_ms = []
    feed = {"input_ids": dummy["input_ids"].numpy(), "attention_mask": dummy["attention_mask"].numpy()}
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = round(float(np.percentile(lat_ms, 95)), 2)

    meta = {
        "encoder": encoder_name,
        "max_length": max_length,
        "temperature": temp,
        "recommended_threshold": tau,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_after": brier_after,
        "estimated_local_offload_pct": offload_pct,
        "estimated_e2e_quality_pct": e2e_pct,
        "router_p95_ms": p95_ms,
    }
    (out_dir / "calibration.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return RouterMetrics(
        temperature=temp,
        ece_before=ece_before,
        ece_after=ece_after,
        brier_after=brier_after,
        recommended_threshold=tau,
        estimated_local_offload_pct=offload_pct,
        estimated_e2e_quality_pct=e2e_pct,
        onnx_path=str(int8_path),
        router_p95_ms=p95_ms,
    )
