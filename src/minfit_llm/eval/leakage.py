"""Exact and fuzzy n-gram / Jaccard contamination guard between training and held-out eval sets."""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeVar

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_BRACKET_TS_RE = re.compile(r"^\s*\[\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\]\s*")
_BARE_ISO_TS_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\s*")
_REQ_ID_RE = re.compile(r"^\s*(?:id|req|msg|case)#?\s*\d+\s*[:\-]\s*", re.IGNORECASE)

_T = TypeVar("_T")


def strip_volatile_prefixes(text: str) -> str:
    """Strip stacked leading timestamps, ISO dates, or request IDs so random prefixes cannot mask leakage."""
    cur = text or ""
    while True:
        nxt = _BRACKET_TS_RE.sub("", cur)
        nxt = _BARE_ISO_TS_RE.sub("", nxt)
        nxt = _REQ_ID_RE.sub("", nxt)
        if nxt == cur:
            return cur
        cur = nxt


def normalize_text(text: str, *, strip_timestamps: bool = True) -> str:
    cleaned = strip_volatile_prefixes(text or "") if strip_timestamps else (text or "")
    return " ".join(_WORD_RE.findall(cleaned.lower()))


def _token_set(text: str, *, strip_timestamps: bool = True) -> set[str]:
    return set(normalize_text(text, strip_timestamps=strip_timestamps).split())


@dataclass
class LeakageReport:
    train_count: int
    eval_count: int
    exact_overlaps: int
    fuzzy_overlaps: int
    overlap_pct: float
    passed: bool
    unique_eval_count: int = 0


class LeakageGuard:
    """Prevents train/DPO/probing data from contaminating frozen held-out val/test sets."""

    def __init__(
        self,
        eval_prompts: list[str],
        jaccard_threshold: float = 0.80,
        *,
        strip_timestamps: bool = True,
    ):
        self.jaccard_threshold = jaccard_threshold
        self.strip_timestamps = strip_timestamps
        non_empty = [p for p in eval_prompts if (p or "").strip()]
        self._raw_eval_count = len(non_empty)
        self._eval_norms: set[str] = {
            normalize_text(p, strip_timestamps=strip_timestamps) for p in non_empty
        }
        self._eval_norms.discard("")
        self._eval_tokens: list[set[str]] = [
            _token_set(p, strip_timestamps=strip_timestamps) for p in non_empty
        ]

    def is_overlap(self, candidate: str) -> tuple[bool, str]:
        norm = normalize_text(candidate, strip_timestamps=self.strip_timestamps)
        if not norm:
            return False, ""
        if norm in self._eval_norms:
            return True, "exact"
        cand_toks = _token_set(candidate, strip_timestamps=self.strip_timestamps)
        if len(cand_toks) < 3:
            return False, ""
        for ev_toks in self._eval_tokens:
            if not ev_toks:
                continue
            inter = len(cand_toks & ev_toks)
            union = len(cand_toks | ev_toks)
            if union > 0 and (inter / union) >= self.jaccard_threshold:
                return True, "fuzzy"
        return False, ""

    def filter_clean_records(
        self,
        records: Iterable[_T],
        prompt_fn: Callable[[_T], str],
    ) -> tuple[list[_T], int]:
        """Keep only records whose canonical prompt does not overlap held-out sets."""
        kept: list[_T] = []
        dropped = 0
        for rec in records:
            hit, _ = self.is_overlap(prompt_fn(rec))
            if hit:
                dropped += 1
            else:
                kept.append(rec)
        return kept, dropped

    def audit(self, train_prompts: list[str]) -> LeakageReport:
        exact = 0
        fuzzy = 0
        for p in train_prompts:
            hit, kind = self.is_overlap(p)
            if hit:
                if kind == "exact":
                    exact += 1
                else:
                    fuzzy += 1
        total_ov = exact + fuzzy
        pct = round(100.0 * total_ov / max(len(train_prompts), 1), 3)
        return LeakageReport(
            train_count=len(train_prompts),
            eval_count=self._raw_eval_count,
            exact_overlaps=exact,
            fuzzy_overlaps=fuzzy,
            overlap_pct=pct,
            passed=(total_ov == 0),
            unique_eval_count=len(self._eval_norms),
        )
