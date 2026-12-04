"""Monotonic word-stream stabilizer for flicker-free YouTube-style live captions."""

from __future__ import annotations

import re


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower())


class TextStabilizer:
    """Locks confirmed word prefixes during an utterance and deduplicates cross-sentence overlaps."""

    def __init__(self) -> None:
        self._current_utterance_id: int = -1
        self._locked_words: list[str] = []
        self._prev_final_tail: list[str] = []

    def reset(self) -> None:
        self._current_utterance_id = -1
        self._locked_words = []
        self._prev_final_tail = []

    def _strip_boundary_overlap(self, words: list[str]) -> list[str]:
        """If a new utterance starts by repeating the last 1..6 words of the prior utterance, strip it."""
        if not words or not self._prev_final_tail:
            return words
        max_k = min(6, len(words), len(self._prev_final_tail))
        norm_new = [_norm_token(w) for w in words[:max_k]]
        norm_prev = [_norm_token(w) for w in self._prev_final_tail]

        for k in range(max_k, 0, -1):
            if norm_new[:k] == norm_prev[-k:] and any(norm_new[:k]):
                return words[k:]
        return words

    def update(self, utterance_id: int, raw_text: str, *, is_final: bool) -> str:
        words = raw_text.strip().split()
        if not words:
            return " ".join(self._locked_words) if utterance_id == self._current_utterance_id else ""

        if utterance_id != self._current_utterance_id:
            self._current_utterance_id = utterance_id
            self._locked_words = []

        words = self._strip_boundary_overlap(words)
        if not words:
            return " ".join(self._locked_words)

        # During interim updates, hold back the trailing 1 word (most likely to be cut off mid-syllable)
        candidate = words if is_final else words[:-1]

        if not self._locked_words:
            self._locked_words = list(candidate)
        else:
            # Find where the new hypothesis aligns with the end of our already-locked words
            # so we only ever append genuinely new trailing words without rewriting what's on screen.
            locked_norm = [_norm_token(w) for w in self._locked_words]
            cand_norm = [_norm_token(w) for w in candidate]

            append_from: int | None = None

            # 1) Direct prefix match or near-match at locked length
            if len(cand_norm) >= len(locked_norm):
                # Anchor on the last 2 locked words (or 1 if short) anywhere near the boundary
                anchor_len = min(2, len(locked_norm))
                anchor = locked_norm[-anchor_len:]
                search_start = max(0, len(locked_norm) - 4)
                search_end = min(len(cand_norm) - anchor_len + 1, len(locked_norm) + 4)
                for idx in range(search_start, max(search_start, search_end)):
                    if cand_norm[idx : idx + anchor_len] == anchor:
                        append_from = idx + anchor_len
                        break

                # Fallback: if candidate simply grew longer than locked, append from len(locked)
                if append_from is None and len(cand_norm) > len(locked_norm):
                    append_from = len(locked_norm)

            if append_from is not None and append_from < len(candidate):
                self._locked_words.extend(candidate[append_from:])
            elif is_final and len(candidate) == len(self._locked_words) and candidate:
                # Allow final pass to add trailing punctuation to the last word cleanly
                if _norm_token(candidate[-1]) == _norm_token(self._locked_words[-1]):
                    self._locked_words[-1] = candidate[-1]

        result = " ".join(self._locked_words).strip()
        if is_final and self._locked_words:
            self._prev_final_tail = list(self._locked_words[-6:])
        return result
