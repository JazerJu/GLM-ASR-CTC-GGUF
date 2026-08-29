from __future__ import annotations
# pyright: reportArgumentType=false, reportOptionalMemberAccess=false

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, List, Sequence

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:  # Keep direct matching usable if pypinyin is installed later.
    Style = None
    lazy_pinyin = None


@dataclass(frozen=True)
class HotwordMatch:
    hotword: str
    score: float
    method: str
    matched: str = ""


def load_hotwords(path: str | Path | None) -> List[str]:
    if not path:
        return []
    path = Path(path)
    if not path.exists():
        return []
    hotwords = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item and not item.startswith("#"):
                hotwords.append(item)
    return hotwords


def _normalize_text(text: str) -> str:
    return re.sub(r"[\s\-_]+", "", text).lower()


def _phoneme_units(text: str) -> List[str]:
    if lazy_pinyin is None or Style is None:
        return list(_normalize_text(text))

    units: List[str] = []
    for char in text:
        if char.isspace() or char in "-_":
            continue
        py = lazy_pinyin(char, style=Style.NORMAL, strict=False, errors=lambda x: x)
        if py:
            units.extend(_normalize_text(p) for p in py if _normalize_text(p))
    return units


def _ratio(a: Sequence[str] | str, b: Sequence[str] | str) -> float:
    return SequenceMatcher(None, a, b).ratio()


class HotwordMatcher:
    """Small pypinyin-based hotword matcher for CTC text.

    It intentionally does not implement the full Fun-ASR hotword radar. Matching is:
    1. normalized direct substring match;
    2. pypinyin/character-window fuzzy match for similar-sounding Chinese text and mixed text.
    """

    def __init__(self, hotwords: Iterable[str] | None = None, threshold: float = 0.72):
        self.threshold = threshold
        self.hotwords = [h.strip() for h in (hotwords or []) if h and h.strip()]

    def match(self, text: str, max_results: int = 10) -> List[HotwordMatch]:
        if not text or not self.hotwords:
            return []

        normalized = _normalize_text(text)
        text_units = _phoneme_units(text)
        matches: List[HotwordMatch] = []

        for hotword in self.hotwords:
            hw_norm = _normalize_text(hotword)
            if not hw_norm:
                continue

            if hw_norm in normalized:
                matches.append(HotwordMatch(hotword=hotword, score=1.0, method="direct", matched=hotword))
                continue

            hw_units = _phoneme_units(hotword)
            if not hw_units or not text_units:
                continue

            best_score = 0.0
            best_window = ""
            target_len = len(hw_units)
            min_len = max(1, target_len - 2)
            max_len = min(len(text_units), target_len + 2)
            for win_len in range(min_len, max_len + 1):
                for start in range(0, len(text_units) - win_len + 1):
                    window = text_units[start : start + win_len]
                    score = _ratio(hw_units, window)
                    if score > best_score:
                        best_score = score
                        best_window = " ".join(window)

            if best_score >= self.threshold:
                matches.append(HotwordMatch(hotword=hotword, score=best_score, method="pypinyin", matched=best_window))

        matches.sort(key=lambda item: (item.score, len(item.hotword)), reverse=True)
        deduped = []
        seen = set()
        for item in matches:
            key = item.hotword.lower()
            if key not in seen:
                deduped.append(item)
                seen.add(key)
        return deduped[:max_results]
