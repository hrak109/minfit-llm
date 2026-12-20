"""Deterministic dataset validation, manifest resolution, and reference-knowledge retrieval."""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SMALL_DATASET_THRESHOLD = 300

PROMPT_FIELD_ALIASES = ("prompt", "instruction", "question", "input", "user", "query")
ANSWER_FIELD_ALIASES = ("answer", "response", "output", "assistant", "completion", "reply")
SUPPORTED_DOC_EXTS = {".txt", ".md", ".markdown", ".json", ".csv", ".tsv", ".yaml", ".yml", ".pdf", ".docx"}


@dataclass
class DatasetValidationReport:
    path: str
    ok: bool
    detected_format: str  # "openai_chat" | "prompt_response" | "prompts_only" | "unknown"
    total_rows: int
    valid_rows: int
    duplicate_prompts: int
    has_multiturn: bool = False
    has_per_sample_system: bool = False
    prompt_field: str = "prompt"
    answer_field: str = "answer"
    is_small: bool = False
    small_threshold: int = SMALL_DATASET_THRESHOLD
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sample_previews: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DomainKnowledgeReport:
    path: str
    ok: bool
    files_loaded: list[str] = field(default_factory=list)
    chunks: list[dict[str, str]] = field(default_factory=list)
    total_chars: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_dataset_manifest(path: Path) -> dict[str, Any] | None:
    """Resolve an `autogen-datasets` output directory or `dataset_manifest.json` file."""
    p = Path(path).expanduser()
    manifest_path: Path | None = None
    if p.is_dir():
        cand = p / "dataset_manifest.json"
        if cand.exists():
            manifest_path = cand
    elif p.name == "dataset_manifest.json" and p.exists():
        manifest_path = p
    elif p.exists() and (p.parent / "dataset_manifest.json").exists():
        manifest_path = p.parent / "dataset_manifest.json"

    if manifest_path is None:
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
    except Exception:
        return None

    rel_ds = str(data.get("dataset_file") or "dataset.jsonl")
    ds_path = Path(rel_ds)
    if not ds_path.is_absolute():
        ds_path = (manifest_path.parent / ds_path).resolve()
    data["manifest_path"] = str(manifest_path.resolve())
    data["resolved_dataset_path"] = str(ds_path)
    return data


def resolve_dataset_input(path: Path) -> tuple[Path, dict[str, Any] | None]:
    """Return `(dataset_file_path, manifest_or_none)` from a file, directory, or manifest."""
    p = Path(path).expanduser()
    manifest = load_dataset_manifest(p)
    if manifest and manifest.get("resolved_dataset_path"):
        resolved = Path(manifest["resolved_dataset_path"])
        if resolved.exists():
            return resolved, manifest
    if p.is_dir():
        for name in ("dataset.jsonl", "sft_train.jsonl", "train.jsonl", "data.jsonl"):
            cand = p / name
            if cand.exists():
                return cand, manifest
    return p, manifest


def _detect_field(row: dict[str, Any], aliases: tuple[str, ...]) -> str | None:
    lower_map = {str(k).lower(): str(k) for k in row}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return None


def validate_dataset_file(
    path: Path,
    require_answers: bool = True,
    small_threshold: int = SMALL_DATASET_THRESHOLD,
    max_preview: int = 3,
) -> DatasetValidationReport:
    """Deterministically validate an uploaded file, dataset_manifest.json, or autogen-datasets folder."""
    p = Path(path).expanduser()
    if p.exists() and (p.is_dir() or p.name == "dataset_manifest.json"):
        resolved, _ = resolve_dataset_input(p)
        p = resolved
    if not p.exists():
        return DatasetValidationReport(
            path=str(p),
            ok=False,
            detected_format="unknown",
            total_rows=0,
            valid_rows=0,
            duplicate_prompts=0,
            small_threshold=small_threshold,
            errors=[f"File not found: {p}"],
        )

    suf = p.suffix.lower()
    raw_rows: list[tuple[int, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    try:
        if suf == ".jsonl":
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    raw_rows.append((lineno, json.loads(line)))
                except json.JSONDecodeError as exc:
                    errors.append(f"Line {lineno}: invalid JSON ({exc.msg})")
        elif suf == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(obj, list):
                errors.append("Expected top-level JSON array of objects.")
            else:
                raw_rows = [(idx, item) for idx, item in enumerate(obj, 1)]
        elif suf == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                for idx, row in enumerate(csv.DictReader(f), 2):
                    raw_rows.append((idx, dict(row)))
        elif suf == ".txt" and not require_answers:
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    raw_rows.append((lineno, {"prompt": line.strip()}))
        else:
            allowed = ".jsonl, .json, .csv" + (", .txt" if not require_answers else "")
            errors.append(f"Unsupported file format '{suf}'. Supported: {allowed}.")
    except Exception as exc:
        errors.append(f"Failed to read file: {exc}")

    if not raw_rows and not errors:
        errors.append("Dataset file is empty (0 rows).")

    if errors and not raw_rows:
        return DatasetValidationReport(
            path=str(p),
            ok=False,
            detected_format="unknown",
            total_rows=0,
            valid_rows=0,
            duplicate_prompts=0,
            small_threshold=small_threshold,
            errors=errors[:20],
        )

    # Auto-detect format from first valid dict row
    first_dict = next((r for _, r in raw_rows if isinstance(r, dict)), None)
    if first_dict is None:
        return DatasetValidationReport(
            path=str(p),
            ok=False,
            detected_format="unknown",
            total_rows=len(raw_rows),
            valid_rows=0,
            duplicate_prompts=0,
            small_threshold=small_threshold,
            errors=errors + ["Rows must be JSON objects / dictionaries."],
        )

    is_chat = isinstance(first_dict.get("messages"), list)
    prompt_key = _detect_field(first_dict, PROMPT_FIELD_ALIASES) or "prompt"
    answer_key = _detect_field(first_dict, ANSWER_FIELD_ALIASES) or "answer"

    if is_chat:
        detected_format = "openai_chat"
    elif require_answers:
        detected_format = "prompt_response"
    else:
        detected_format = "prompts_only"

    valid_rows = 0
    has_multiturn = False
    has_per_sample_system = False
    seen_prompts: set[str] = set()
    dup_count = 0
    previews: list[dict[str, str]] = []

    for lineno, row in raw_rows:
        if not isinstance(row, dict):
            errors.append(f"Row {lineno}: expected object, got {type(row).__name__}")
            continue

        if is_chat:
            msgs = row.get("messages")
            if not isinstance(msgs, list) or not msgs:
                errors.append(f"Row {lineno}: missing or empty 'messages' list")
                continue
            sys_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "system" and str(m.get("content", "")).strip()]
            user_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip()]
            asst_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant" and str(m.get("content", "")).strip()]
            if sys_msgs:
                has_per_sample_system = True
            if len(user_msgs) > 1 or len(asst_msgs) > 1:
                has_multiturn = True
            if not user_msgs:
                errors.append(f"Row {lineno}: no non-empty 'user' message in 'messages'")
                continue
            if require_answers and not asst_msgs:
                errors.append(f"Row {lineno}: no non-empty 'assistant' message in 'messages'")
                continue
            prompt_text = str(user_msgs[-1]["content"]).strip()
            answer_text = str(asst_msgs[-1]["content"]).strip() if asst_msgs else ""
            sys_text = str(sys_msgs[0]["content"]).strip() if sys_msgs else ""
        else:
            prompt_text = str(row.get(prompt_key, "") or "").strip()
            answer_text = str(row.get(answer_key, "") or "").strip()
            sys_text = str(row.get("system_prompt", "") or "").strip()
            if sys_text:
                has_per_sample_system = True
            if not prompt_text:
                errors.append(f"Row {lineno}: missing/empty prompt field '{prompt_key}'")
                continue
            if require_answers and not answer_text:
                errors.append(f"Row {lineno}: missing/empty response field '{answer_key}'")
                continue

        valid_rows += 1
        norm_p = " ".join(prompt_text.lower().split())
        if norm_p in seen_prompts:
            dup_count += 1
        else:
            seen_prompts.add(norm_p)

        if len(previews) < max_preview:
            previews.append(
                {
                    "prompt": prompt_text,
                    "response": answer_text,
                    "system": sys_text,
                }
            )

    is_small = valid_rows < small_threshold
    if is_small and valid_rows > 0:
        warnings.append(
            f"Dataset has {valid_rows} valid row(s), which is below the recommended {small_threshold} rows "
            "for reliable fine-tuning + held-out evaluation."
        )
    if dup_count > 0:
        warnings.append(f"Found {dup_count} duplicate prompt(s).")

    ok = valid_rows > 0 and len(errors) == 0
    return DatasetValidationReport(
        path=str(p),
        ok=ok,
        detected_format=detected_format,
        total_rows=len(raw_rows),
        valid_rows=valid_rows,
        duplicate_prompts=dup_count,
        has_multiturn=has_multiturn,
        has_per_sample_system=has_per_sample_system,
        prompt_field=prompt_key,
        answer_field=answer_key,
        is_small=is_small,
        small_threshold=small_threshold,
        errors=errors[:25],
        warnings=warnings,
        sample_previews=previews,
    )


def _read_single_doc(path: Path) -> tuple[str, str | None]:
    suf = path.suffix.lower()
    if suf in {".txt", ".md", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="replace"), None
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(obj, ensure_ascii=False, indent=2), None
    if suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        lines = [" | ".join(f"{k}: {v}" for k, v in r.items()) for r in rows]
        return "\n".join(lines), None
    if suf == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError:
            return "", f"Cannot read PDF '{path.name}': install optional docs extra (`pip install -e '.[docs]'` or `pip install pypdf`)."
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p), None
    if suf == ".docx":
        try:
            import docx  # type: ignore
        except ImportError:
            return "", f"Cannot read DOCX '{path.name}': install optional docs extra (`pip install -e '.[docs]'` or `pip install python-docx`)."
        document = docx.Document(str(path))
        paras = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(paras), None
    # Flexible fallback: read any other text-based file (.yaml, .tsv, .xml, .log, etc.) as UTF-8
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except Exception as exc:
        return "", f"Could not read '{path.name}' as text: {exc}"


def _chunk_text(text: str, source: str, chunk_chars: int = 1800, overlap: int = 200) -> list[dict[str, str]]:
    clean = text.strip()
    if not clean:
        return []
    chunks: list[dict[str, str]] = []
    start = 0
    idx = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_chars)
        if end < len(clean):
            nl = clean.rfind("\n", start + chunk_chars // 2, end)
            if nl > start:
                end = nl
        piece = clean[start:end].strip()
        if piece:
            chunks.append({"source": source, "chunk_id": f"{source}#c{idx}", "text": piece})
            idx += 1
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_domain_knowledge(path: Path, chunk_chars: int = 1800) -> DomainKnowledgeReport:
    """Load and chunk a domain-knowledge file or directory (.txt, .md, .pdf, .docx, .json, .csv)."""
    p = Path(path).expanduser()
    if not p.exists():
        return DomainKnowledgeReport(path=str(p), ok=False, errors=[f"Path not found: {p}"])

    files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_DOC_EXTS) if p.is_dir() else [p]
    if not files:
        return DomainKnowledgeReport(
            path=str(p),
            ok=False,
            errors=[f"No supported documents found in {p} ({', '.join(sorted(SUPPORTED_DOC_EXTS))})."],
        )

    files_loaded: list[str] = []
    chunks: list[dict[str, str]] = []
    errors: list[str] = []
    warnings: list[str] = []
    total_chars = 0

    for fp in files:
        try:
            text, err = _read_single_doc(fp)
        except Exception as exc:
            errors.append(f"Failed to read '{fp.name}': {exc}")
            continue
        if err:
            errors.append(err)
            continue
        if not text.strip():
            warnings.append(f"'{fp.name}' contained no extractable text.")
            continue
        files_loaded.append(str(fp))
        total_chars += len(text)
        chunks.extend(_chunk_text(text, fp.name, chunk_chars=chunk_chars))

    ok = len(chunks) > 0 and len(errors) == 0
    if not chunks and not errors:
        errors.append("No text chunks could be extracted from the provided path.")
    return DomainKnowledgeReport(
        path=str(p),
        ok=ok,
        files_loaded=files_loaded,
        chunks=chunks,
        total_chars=total_chars,
        errors=errors,
        warnings=warnings,
    )


_RETRIEVER_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "you", "your", "are", "this", "that", "from", "have", "not",
        "all", "can", "any", "one", "use", "user", "role", "tone", "lang", "language", "system",
        "prompt", "response", "output", "json", "text", "name", "style", "format", "rules", "rule",
        "only", "must", "never", "always", "into", "about", "when", "what", "how", "will", "should",
        "keep", "make", "give", "then", "than", "also", "very", "just", "like", "more", "some",
        "such", "each", "both", "other", "over", "after", "before", "under", "between", "through",
        "during", "without", "within", "but", "per", "via", "now", "today", "time", "date",
        "message", "messages", "assistant", "reply", "answer", "context", "session", "block",
        "line", "compact", "single", "active", "character", "strictly", "mention", "call",
        "exact", "english", "korean", "casual", "formal", "loving", "roast", "hype", "concise",
        "supportive", "small", "medium", "large", "regular", "details", "below", "verify",
        "check", "confirm", "item", "items", "option", "options", "label", "value", "values",
        "number", "count", "total", "unit", "piece", "pieces", "half", "full", "size", "type",
        "action", "create", "title", "content", "body", "topic", "memory", "location",
        "service", "username", "secret", "event",
    }
)


def retrieve_reference_context(
    query: str,
    chunks: list[dict[str, str]],
    top_k: int = 3,
    max_chars: int = 2400,
    min_hits: int = 1,
    use_idf: bool = True,
) -> str:
    """Fast zero-dependency BM25-lite / lexical retriever for grounding teacher/judge prompts."""
    if not chunks or not query.strip():
        return ""
    q_lower = query.lower()
    q_ascii = {w for w in re.findall(r"[a-z0-9]{3,}", q_lower) if w not in _RETRIEVER_STOPWORDS and not w.isdigit()}
    q_non_ascii = {w for w in re.findall(r"[^\x00-\x7f]{2,}", q_lower)}
    if not q_ascii and not q_non_ascii:
        return ""

    chunk_tokens_list: list[set[str]] = [set(re.findall(r"[a-z0-9]{3,}", ch["text"].lower())) for ch in chunks]
    df: dict[str, int] = {}
    if use_idf and len(chunks) >= 2:
        for toks in chunk_tokens_list:
            for tok in toks:
                df[tok] = df.get(tok, 0) + 1

    def _idf(tok: str) -> float:
        if not use_idf or len(chunks) < 2:
            return 1.0
        return math.log((len(chunks) + 1.0) / (df.get(tok, 1) + 0.5)) + 0.5

    scored: list[tuple[float, int, dict[str, str]]] = []
    for ch, chunk_ascii in zip(chunks, chunk_tokens_list, strict=False):
        txt_lower = ch["text"].lower()
        ascii_hits = 0
        ascii_score = 0.0
        for t in q_ascii:
            matched_tok: str | None = None
            if t in chunk_ascii:
                matched_tok = t
            elif t.endswith("s") and len(t) >= 4 and t[:-1] in chunk_ascii:
                matched_tok = t[:-1]
            elif f"{t}s" in chunk_ascii:
                matched_tok = f"{t}s"
            if matched_tok is not None:
                ascii_hits += 1
                ascii_score += _idf(matched_tok)

        matched_non_ascii: set[str] = set()
        if q_non_ascii:
            chunk_non_ascii = set(re.findall(r"[^\x00-\x7f]{2,}", txt_lower))
            for w in chunk_non_ascii:
                if w in q_lower:
                    matched_non_ascii.add(w)
            for t in q_non_ascii:
                if t in txt_lower:
                    matched_non_ascii.add(t)

        hits = ascii_hits + len(matched_non_ascii)
        score = ascii_score + 2.0 * len(matched_non_ascii)
        if hits < min_hits:
            continue
        if use_idf and min_hits >= 2 and len(chunks) >= 3 and score < (min_hits * 0.85):
            continue
        scored.append((score, hits, ch))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    picked = [ch for _, _, ch in scored[:top_k]]
    if not picked:
        return ""
    out_parts: list[str] = []
    used = 0
    for ch in picked:
        block = f"[{ch['source']}]\n{ch['text']}"
        if used + len(block) > max_chars and out_parts:
            break
        out_parts.append(block[: max_chars - used])
        used += len(block)
    return "\n\n---\n\n".join(out_parts)

