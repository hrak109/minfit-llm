"""Deterministic dataset validation, domain-knowledge document loading, and teacher batch previews."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable

from rightsize_llm.task import extract_json_payload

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


def _detect_field(row: dict[str, Any], aliases: tuple[str, ...]) -> str | None:
    lower_map = {str(k).lower(): str(k) for k in row.keys()}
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
    """Deterministically validate an uploaded JSONL, JSON, CSV, or TXT dataset file."""
    p = Path(path).expanduser()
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
    for ch, chunk_ascii in zip(chunks, chunk_tokens_list):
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


def load_system_prompts_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load a list of system prompts / persona instructions (.jsonl, .json, .csv, .txt, .md)."""
    p = Path(path).expanduser()
    if not p.exists():
        return [], [f"File not found: {p}"]
    if p.is_dir():
        return [], [f"Expected a file, got a directory: {p}"]

    ext = p.suffix.lower()
    raw_items: list[dict[str, Any]] = []
    errors: list[str] = []

    def _normalize(rec: Any, idx: int) -> dict[str, Any] | None:
        if isinstance(rec, str) and rec.strip():
            return {"system_prompt": rec.strip(), "student_system_prompt": "", "category": f"persona_{idx}", "weight": 1.0}
        if isinstance(rec, dict):
            sp = (
                rec.get("system_prompt")
                or rec.get("system")
                or rec.get("instruction")
                or rec.get("instructions")
                or ""
            )
            sp_s = str(sp).strip()
            if not sp_s:
                return None
            stu = str(rec.get("student_system_prompt") or rec.get("compact_system_prompt") or "").strip()
            cat = str(rec.get("category") or rec.get("role") or rec.get("name") or f"persona_{idx}").strip()
            try:
                weight = max(0.1, float(rec.get("weight", 1.0) or 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            out: dict[str, Any] = {
                "system_prompt": sp_s,
                "student_system_prompt": stu,
                "category": cat,
                "weight": weight,
            }
            if "use_reference" in rec and rec["use_reference"] is not None and str(rec["use_reference"]).strip() != "":
                raw_ur = rec["use_reference"]
                if isinstance(raw_ur, bool):
                    out["use_reference"] = raw_ur
                else:
                    out["use_reference"] = str(raw_ur).strip().lower() in {"true", "1", "yes", "y"}
            return out
        return None

    try:
        if ext == ".jsonl":
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                norm = _normalize(obj, i)
                if norm:
                    raw_items.append(norm)
                else:
                    errors.append(f"Line {i}: missing 'system_prompt' (or 'instruction'/'system') field.")
        elif ext == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = [data]
            if not isinstance(data, list):
                return [], ["JSON file must contain an object or array of system prompts."]
            for i, obj in enumerate(data, 1):
                norm = _normalize(obj, i)
                if norm:
                    raw_items.append(norm)
        elif ext == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                for i, row in enumerate(csv.DictReader(f), 1):
                    norm = _normalize(row, i)
                    if norm:
                        raw_items.append(norm)
        else:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            blocks = [b.strip() for b in re.split(r"\n\s*---+\s*\n", text) if b.strip()]
            if not blocks and text:
                blocks = [text]
            for i, blk in enumerate(blocks, 1):
                raw_items.append({"system_prompt": blk, "student_system_prompt": "", "category": f"persona_{i}"})
    except Exception as exc:
        return [], [f"Failed to parse {p.name}: {exc}"]

    if not raw_items:
        errors.append(f"No valid system prompts found in {p.name}.")
    return raw_items, errors


def _category_allows_ref(entry: dict[str, Any], cat: str, reference_categories: list[str] | None) -> bool:
    if entry.get("use_reference") is False:
        return False
    if entry.get("use_reference") is True:
        return True
    cats = [c.strip().lower() for c in (reference_categories or []) if c.strip()]
    if not cats:
        return True
    cat_l = (cat or "").strip().lower()
    return any(cat_l == rc or cat_l.startswith(rc) for rc in cats)


def _synthesize_prior_history(
    teacher_sys: str,
    cat: str,
    u_prompt: str,
    teacher_fn: Callable[[list[dict[str, str]]], str],
) -> list[dict[str, str]]:
    """Synthesize a short 1-2 turn prior conversation (possibly conversational/off-format) before the final turn."""
    sys_msg = (
        "You create realistic prior conversation context leading up to a user's next message. "
        "Generate 1 or 2 realistic (user, assistant) prior turns that could naturally precede the final prompt. "
        "Keep prior assistant replies conversational (natural prose without structured blocks so the model must recover format on the final turn).\n"
        'Return ONLY a JSON array: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...].'
    )
    usr_msg = (
        f"CATEGORY: {cat}\nSYSTEM CONTEXT:\n{teacher_sys[:400]}\n\n"
        f"UPCOMING FINAL USER MESSAGE:\n{u_prompt}\n\n"
        "Generate 1-2 brief prior (user, assistant) turns."
    )
    try:
        raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
        parsed, err = extract_json_payload(raw)
        if err or not isinstance(parsed, list):
            return []
        history: list[dict[str, str]] = []
        expected_role = "user"
        for msg in parsed[:4]:
            if not isinstance(msg, dict):
                continue
            r = str(msg.get("role") or "").strip().lower()
            c = str(msg.get("content") or "").strip()
            if r == expected_role and c:
                history.append({"role": r, "content": c})
                expected_role = "assistant" if expected_role == "user" else "user"
        # Must end cleanly on an assistant turn before the final user message
        if len(history) % 2 == 1:
            history.pop()
        return history
    except Exception:
        return []


def generate_from_system_prompts_batch(
    system_entries: list[dict[str, Any]],
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int = 10,
    reference_chunks: list[dict[str, str]] | None = None,
    reference_note: str = "",
    workers: int = 1,
    seen_prompts_by_cat: dict[str, list[str]] | None = None,
    reference_categories: list[str] | None = None,
    use_idf: bool = True,
    multiturn_ratio: float = 0.0,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Two-step synthesis: invent diverse role-aligned user prompts, then answer each with its real system prompt."""
    if not system_entries or count <= 0:
        return []

    eff_rng = rng or random.Random(42)
    ref_hdr = f"VERIFIED REFERENCE KNOWLEDGE ({reference_note}):" if reference_note else "VERIFIED REFERENCE KNOWLEDGE:"
    pending: list[tuple[dict[str, Any], str, str]] = []
    per_entry = max(1, (count + len(system_entries) - 1) // len(system_entries))

    for entry in system_entries:
        if len(pending) >= count:
            break
        need = min(per_entry, 8, count - len(pending))
        teacher_sys = entry["system_prompt"]
        cat = entry.get("category") or "general"
        allow_ref = _category_allows_ref(entry, cat, reference_categories)

        role_ref = (
            retrieve_reference_context(
                f"{cat} {teacher_sys}",
                reference_chunks or [],
                top_k=2,
                max_chars=1200,
                min_hits=2,
                use_idf=use_idf,
            )
            if allow_ref
            else ""
        )
        ref_block = f"\n{ref_hdr}\n{role_ref}\n" if role_ref else ""

        prior_list = (seen_prompts_by_cat or {}).get(cat) or []
        avoid_block = ""
        if prior_list:
            recent = prior_list[-12:]
            avoid_lines = "\n".join(f"- {p[:120]}" for p in recent)
            avoid_block = (
                "\nAVOID REPEATING THESE ALREADY-USED TOPICS/PROMPTS "
                "(invent fresh scenarios, entities, phrasing, and edge cases):\n"
                f"{avoid_lines}\n"
            )

        sys_step_a = (
            "You are an expert dataset designer. Given an assistant's SYSTEM PROMPT below, invent "
            f"{need} diverse, realistic user messages that a real user would send to this assistant. "
            "Strictly match the target role, domain, topic, and language implied by the SYSTEM PROMPT.\n"
            'Return ONLY a JSON array of user prompt strings: ["user message 1", "user message 2", ...].'
        )
        usr_step_a = (
            f"CATEGORY: {cat}\n"
            f"SYSTEM PROMPT:\n{teacher_sys}\n"
            f"{ref_block}"
            f"{avoid_block}\n"
            f"Invent {need} distinct, realistic user prompts only (do NOT include assistant replies)."
        )
        raw_a = teacher_fn([{"role": "system", "content": sys_step_a}, {"role": "user", "content": usr_step_a}])
        parsed_a, err_a = extract_json_payload(raw_a)
        if err_a or not isinstance(parsed_a, list):
            continue
        for item in parsed_a:
            u_prompt = ""
            if isinstance(item, str):
                u_prompt = item.strip()
            elif isinstance(item, dict):
                for key in PROMPT_FIELD_ALIASES:
                    if item.get(key):
                        u_prompt = str(item[key]).strip()
                        break
            if u_prompt:
                pending.append((entry, u_prompt, role_ref))
                if len(pending) >= count:
                    break

    use_mt_flags = [bool(multiturn_ratio > 0.0 and eff_rng.random() < multiturn_ratio) for _ in pending]

    def _answer_one(task_item: tuple[dict[str, Any], str, str], add_mt: bool) -> dict[str, Any] | None:
        entry, u_prompt, role_ref = task_item
        teacher_sys = entry["system_prompt"]
        student_sys = entry.get("student_system_prompt") or teacher_sys
        cat = entry.get("category") or "general"
        allow_ref = _category_allows_ref(entry, cat, reference_categories)
        prompt_ref = (
            retrieve_reference_context(
                u_prompt,
                reference_chunks or [],
                top_k=3,
                max_chars=2400,
                min_hits=1,
                use_idf=use_idf,
            )
            if allow_ref
            else ""
        )
        eff_ref = (prompt_ref or role_ref) if allow_ref else ""
        sys_content = f"{teacher_sys}\n\n{ref_hdr}\n{eff_ref}" if eff_ref else teacher_sys
        history = _synthesize_prior_history(teacher_sys, cat, u_prompt, teacher_fn) if add_mt else []
        msgs = [{"role": "system", "content": sys_content}, *history, {"role": "user", "content": u_prompt}]
        reply = teacher_fn(msgs).strip()
        if not reply:
            return None
        out: dict[str, Any] = {
            "system": student_sys,
            "teacher_system": teacher_sys,
            "prompt": u_prompt,
            "response": reply,
            "category": cat,
        }
        if history:
            out["history"] = history
        return out

    results: list[dict[str, Any]] = []
    if workers > 1 and len(pending) > 1:
        ordered: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
            futs = {pool.submit(_answer_one, item, mt): idx for idx, (item, mt) in enumerate(zip(pending, use_mt_flags))}
            for fut in as_completed(futs):
                idx = futs[fut]
                res = fut.result()
                if res is not None:
                    ordered[idx] = res
        for idx in sorted(ordered):
            results.append(ordered[idx])
    else:
        for item, mt in zip(pending, use_mt_flags):
            res = _answer_one(item, mt)
            if res is not None:
                results.append(res)
    return results[:count]


def parse_messy_file_with_teacher(
    path: Path,
    instructions: str,
    system_prompt: str,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int = 10,
    reference_chunks: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Use the teacher model to flexibly parse/repair a messy or non-standard file into clean (prompt, response) pairs."""
    doc_rep = load_domain_knowledge(path, chunk_chars=2400)
    if not doc_rep.ok or not doc_rep.chunks:
        raw_text = Path(path).expanduser().read_text(encoding="utf-8", errors="replace")
        chunks = _chunk_text(raw_text, Path(path).name, chunk_chars=2400)
    else:
        chunks = doc_rep.chunks
    results: list[dict[str, str]] = []
    per_chunk = max(1, (count + len(chunks) - 1) // len(chunks))
    for chunk in chunks:
        if len(results) >= count:
            break
        need = min(per_chunk, count - len(results))
        ref_txt = retrieve_reference_context(chunk["text"][:400], reference_chunks or [])
        ref_block = f"\nVERIFIED REFERENCE KNOWLEDGE:\n{ref_txt}\n" if ref_txt else ""
        sys_msg = (
            "You are a flexible dataset parser and cleaner. Extract or repair the provided raw/malformed "
            f"dataset excerpt into up to {need} clean, well-formed (prompt, response) training pairs.\n"
            'Return ONLY a JSON array: [{"prompt": "...", "response": "...", "category": "..."}].'
        )
        usr_msg = (
            f"INSTRUCTIONS: {instructions or 'Clean and normalize into accurate (prompt, response) pairs.'}\n"
            f"TARGET ASSISTANT STYLE: {system_prompt}\n"
            f"{ref_block}\n"
            f"RAW DATA EXCERPT:\n{chunk['text']}"
        )
        raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
        parsed, err = extract_json_payload(raw)
        if not err and isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("prompt") and (item.get("response") or item.get("answer")):
                    results.append(
                        {
                            "prompt": str(item["prompt"]).strip(),
                            "response": str(item.get("response") or item.get("answer")).strip(),
                            "category": str(item.get("category", "parsed")).strip(),
                        }
                    )
                    if len(results) >= count:
                        break
    return results[:count]


def generate_domain_knowledge_batch(
    chunks: list[dict[str, str]],
    instructions: str,
    system_prompt: str,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int = 5,
    reference_chunks: list[dict[str, str]] | None = None,
    reference_note: str = "",
) -> list[dict[str, str]]:
    """Use the teacher model to generate grounded (prompt, response) pairs from domain chunks."""
    if not chunks:
        return []
    results: list[dict[str, str]] = []
    per_chunk = max(1, (count + len(chunks) - 1) // len(chunks))
    for chunk in chunks:
        if len(results) >= count:
            break
        need = min(per_chunk, count - len(results))
        ref_txt = retrieve_reference_context(chunk["text"][:400], reference_chunks or [])
        ref_hdr = f"VERIFIED REFERENCE KNOWLEDGE ({reference_note}):" if reference_note else "VERIFIED REFERENCE KNOWLEDGE:"
        ref_block = f"\n{ref_hdr}\n{ref_txt}\n" if ref_txt else ""
        sys_msg = (
            "You are an expert dataset creator. Using ONLY the provided domain knowledge excerpt, "
            f"generate {need} realistic, high-value (prompt, response) training pairs.\n"
            'Return ONLY a JSON array: [{"prompt": "...", "response": "...", "category": "..."}].'
        )
        usr_msg = (
            f"SOURCE: {chunk['source']}\n"
            f"INSTRUCTIONS: {instructions or 'Generate clear, accurate Q&A and practical task pairs.'}\n"
            f"TARGET ASSISTANT STYLE: {system_prompt}\n"
            f"{ref_block}\n"
            f"KNOWLEDGE EXCERPT:\n{chunk['text']}"
        )
        raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
        parsed, err = extract_json_payload(raw)
        if not err and isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("prompt") and (item.get("response") or item.get("answer")):
                    results.append(
                        {
                            "prompt": str(item["prompt"]).strip(),
                            "response": str(item.get("response") or item.get("answer")).strip(),
                            "category": str(item.get("category", chunk["source"])).strip(),
                        }
                    )
                    if len(results) >= count:
                        break
    return results


def generate_few_shot_batch(
    seed_pairs: list[dict[str, str]],
    instructions: str,
    system_prompt: str,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int = 5,
    reference_chunks: list[dict[str, str]] | None = None,
    reference_note: str = "",
) -> list[dict[str, str]]:
    """Generate new (prompt, response) pairs matching the format and tone of user-provided few-shot examples."""
    examples_blob = json.dumps(seed_pairs[:8], ensure_ascii=False, indent=2)
    ref_query = instructions or " ".join(p.get("prompt", "") for p in seed_pairs[:4])
    ref_txt = retrieve_reference_context(ref_query, reference_chunks or [])
    ref_hdr = f"VERIFIED REFERENCE KNOWLEDGE ({reference_note}):" if reference_note else "VERIFIED REFERENCE KNOWLEDGE:"
    ref_block = f"\n{ref_hdr}\n{ref_txt}\n" if ref_txt else ""
    sys_msg = (
        "You are an expert synthetic dataset generator. Study the user's example (prompt, response) pairs "
        "carefully and generate brand-new, diverse pairs in the EXACT same format, tone, and structure.\n"
        'Return ONLY a JSON array: [{"prompt": "...", "response": "...", "category": "..."}].'
    )
    usr_msg = (
        f"ADDITIONAL GUIDANCE: {instructions or 'Match the examples closely while varying topics and edge cases.'}\n"
        f"SYSTEM PROMPT: {system_prompt}\n"
        f"{ref_block}\n"
        f"EXAMPLE PAIRS:\n{examples_blob}\n\n"
        f"Generate {count} brand-new, distinct (prompt, response) pairs."
    )
    raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
    parsed, err = extract_json_payload(raw)
    results: list[dict[str, str]] = []
    if not err and isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and item.get("prompt") and (item.get("response") or item.get("answer")):
                results.append(
                    {
                        "prompt": str(item["prompt"]).strip(),
                        "response": str(item.get("response") or item.get("answer")).strip(),
                        "category": str(item.get("category", "general")).strip(),
                    }
                )
    return results[:count]


def run_dataset_preview(
    spec: dict[str, Any],
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int = 10,
) -> dict[str, Any]:
    """Generate or spot-check a preview batch (default 10 examples) from a saved dataset spec."""
    mode = spec.get("mode", "goal_description")
    sys_prompt = spec.get("system_prompt", "You are a helpful, accurate assistant.")
    instructions = spec.get("goal_description", "")
    samples: list[dict[str, str]] = []
    notes: list[str] = []

    ref_chunks: list[dict[str, str]] = []
    if spec.get("reference_knowledge_path"):
        ref_rep = load_domain_knowledge(Path(spec["reference_knowledge_path"]))
        if ref_rep.ok:
            ref_chunks = ref_rep.chunks
            notes.append(f"Loaded reference knowledge addon ({len(ref_chunks)} chunks from {len(ref_rep.files_loaded)} file(s)).")

    if mode == "teacher_parsed_file":
        samples = parse_messy_file_with_teacher(
            Path(spec["train_path"]),
            instructions=instructions,
            system_prompt=sys_prompt,
            teacher_fn=teacher_fn,
            count=count,
            reference_chunks=ref_chunks,
        )
        notes.append(f"Teacher flexibly parsed {len(samples)} sample pair(s) from '{Path(spec['train_path']).name}'.")

    elif mode == "domain_knowledge":
        doc_rep = load_domain_knowledge(Path(spec["context_path"]))
        if not doc_rep.ok:
            return {"ok": False, "mode": mode, "errors": doc_rep.errors, "samples": []}
        samples = generate_domain_knowledge_batch(
            doc_rep.chunks[: max(count, 5)],
            instructions=instructions,
            system_prompt=sys_prompt,
            teacher_fn=teacher_fn,
            count=count,
            reference_chunks=ref_chunks,
            reference_note=str(spec.get("reference_knowledge_note") or ""),
        )
        notes.append(f"Teacher generated {len(samples)} preview pair(s) from {len(doc_rep.files_loaded)} knowledge file(s).")

    elif mode == "few_shot_examples":
        seeds = list(spec.get("few_shot_pairs") or [])
        if not seeds and spec.get("train_path"):
            rep = validate_dataset_file(Path(spec["train_path"]), require_answers=True, max_preview=6)
            seeds = [{"prompt": p["prompt"], "response": p["response"]} for p in rep.sample_previews]
        samples = generate_few_shot_batch(
            seeds,
            instructions,
            sys_prompt,
            teacher_fn,
            count=count,
            reference_chunks=ref_chunks,
            reference_note=str(spec.get("reference_knowledge_note") or ""),
        )
        notes.append(f"Teacher generated {len(samples)} preview pair(s) from {len(seeds)} seed example(s).")

    elif mode == "system_prompts":
        entries, sp_errs = load_system_prompts_file(Path(spec["train_path"]))
        if sp_errs and not entries:
            return {"ok": False, "mode": mode, "errors": sp_errs, "samples": []}
        samples = generate_from_system_prompts_batch(
            entries,
            teacher_fn,
            count=count,
            reference_chunks=ref_chunks,
            reference_note=str(spec.get("reference_knowledge_note") or ""),
            reference_categories=list(spec.get("reference_categories") or []),
            use_idf=bool(spec.get("idf_reference_retrieval", True)),
            multiturn_ratio=float(spec.get("multiturn_ratio") or 0.0),
        )
        notes.append(f"Teacher generated {len(samples)} preview pair(s) across {len(entries)} system prompt(s).")

    elif mode == "prompts_only":
        rep = validate_dataset_file(Path(spec["train_path"]), require_answers=False, max_preview=count)
        if not rep.ok:
            return {"ok": False, "mode": mode, "errors": rep.errors, "samples": []}
        for p in rep.sample_previews[:count]:
            ref_txt = retrieve_reference_context(p["prompt"], ref_chunks)
            sys_c = (p.get("system") or sys_prompt) + (f"\n\nVERIFIED REFERENCE KNOWLEDGE:\n{ref_txt}" if ref_txt else "")
            ans = teacher_fn(
                [
                    {"role": "system", "content": sys_c},
                    {"role": "user", "content": p["prompt"]},
                ]
            ).strip()
            samples.append({"prompt": p["prompt"], "response": ans, "category": "general"})
        notes.append(f"Teacher generated {len(samples)} preview response(s) from uploaded prompts.")

    elif mode == "goal_description":
        ref_txt = retrieve_reference_context(instructions, ref_chunks)
        ref_block = f"\nVERIFIED REFERENCE KNOWLEDGE:\n{ref_txt}\n" if ref_txt else ""
        sys_msg = (
            "You are an expert dataset designer. Given a task description, generate diverse, "
            "realistic (prompt, response) training pairs.\n"
            'Return ONLY a JSON array: [{"prompt": "...", "response": "...", "category": "..."}].'
        )
        usr_msg = (
            f"TASK DESCRIPTION:\n{instructions}\n\n"
            f"TARGET ASSISTANT STYLE:\n{sys_prompt}\n"
            f"{ref_block}\n"
            f"Generate {count} distinct, realistic (prompt, response) pairs."
        )
        raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
        parsed, err = extract_json_payload(raw)
        if not err and isinstance(parsed, list):
            for item in parsed[:count]:
                if isinstance(item, dict) and item.get("prompt") and (item.get("response") or item.get("answer")):
                    samples.append(
                        {
                            "prompt": str(item["prompt"]).strip(),
                            "response": str(item.get("response") or item.get("answer")).strip(),
                            "category": str(item.get("category", "general")).strip(),
                        }
                    )
        notes.append(f"Teacher generated {len(samples)} preview pair(s) from task description.")

    else:
        # Uploaded prompt_answer_pairs / direct_dataset: optional teacher spot-check or augmentation preview
        rep = validate_dataset_file(Path(spec["train_path"]), require_answers=True, max_preview=count)
        if not rep.ok:
            return {"ok": False, "mode": mode, "errors": rep.errors, "samples": []}
        if spec.get("augment_with_teacher"):
            seeds = [{"prompt": p["prompt"], "response": p["response"]} for p in rep.sample_previews]
            samples = generate_few_shot_batch(seeds, instructions, sys_prompt, teacher_fn, count=count)
            notes.append(
                f"Uploaded file has {rep.valid_rows} row(s). Teacher generated {len(samples)} augmentation preview(s)."
            )
        else:
            ctx_block = f"\nDATASET ROLE & CONTEXT:\n{instructions}\n" if instructions else ""
            ref_note = str(spec.get("reference_knowledge_note") or "").strip()
            for item in rep.sample_previews[:count]:
                ref_txt = retrieve_reference_context(item["prompt"], ref_chunks)
                ref_hdr = f"VERIFIED REFERENCE KNOWLEDGE ({ref_note}):" if ref_note else "VERIFIED REFERENCE KNOWLEDGE:"
                ref_block = f"\n\n{ref_hdr}\n{ref_txt}" if ref_txt else ""
                sys_block = f"SYSTEM PROMPT:\n{item['system']}\n\n" if item.get("system") else ""
                judge_raw = teacher_fn(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Review this training (prompt, response) pair for format, factual accuracy, and role alignment."
                                f"{ctx_block}"
                                'Return JSON: {"ok": true/false, "note": "short reason"}.'
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"{sys_block}PROMPT:\n{item['prompt']}\n\nRESPONSE:\n{item['response']}{ref_block}",
                        },
                    ]
                )
                parsed, err = extract_json_payload(judge_raw)
                verdict = parsed.get("note", "OK") if (not err and isinstance(parsed, dict)) else judge_raw[:120]
                samples.append(
                    {
                        "system": item.get("system", ""),
                        "prompt": item["prompt"],
                        "response": item["response"],
                        "category": f"teacher_check: {verdict}",
                    }
                )
            notes.append(f"Teacher spot-checked {len(samples)} sample(s) from {rep.valid_rows} uploaded row(s).")

    return {
        "ok": len(samples) > 0,
        "mode": mode,
        "notes": notes,
        "errors": [] if samples else ["Teacher returned no parseable preview examples."],
        "samples": samples,
    }
