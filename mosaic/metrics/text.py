"""Character and Word Error Rate for the inscription branch.

Pure python (no ``jiwer``/``editdistance`` dependency) so the inscription tests
run anywhere.

A note that belongs in the thesis: CER/WER are *not* scale-free. A corpus-level
rate (total edits / total reference length) and the mean of per-sample rates
give different numbers, and per-sample means are dominated by short inscriptions
- exactly the fragmentary ones. We report corpus-level as the headline and
provide the per-sample mean alongside it.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Sequence

__all__ = [
    "levenshtein",
    "character_error_rate",
    "word_error_rate",
    "corpus_cer",
    "corpus_wer",
    "normalize_transliteration",
    "evaluate_transcriptions",
]


def levenshtein(reference: Sequence, hypothesis: Sequence) -> int:
    """Edit distance between two sequences (of characters or of words).

    Two-row dynamic programme: O(len(ref) * len(hyp)) time, O(min) space.
    """
    if reference == hypothesis:
        return 0
    if len(reference) == 0:
        return len(hypothesis)
    if len(hypothesis) == 0:
        return len(reference)

    # Iterate over the shorter sequence in the inner loop.
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, start=1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp_token in enumerate(hypothesis, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (ref_token != hyp_token)
            current[j] = min(insertion, deletion, substitution)
        previous = current
    return previous[-1]


def normalize_transliteration(
    text: str,
    lowercase: bool = True,
    strip_accents: bool = True,
    collapse_whitespace: bool = True,
    remove_punctuation: bool = False,
    expand_epigraphic: bool = True,
) -> str:
    """Normalise text before scoring.

    Epigraphic conventions matter here. EDH transcriptions carry editorial
    markup that no OCR model can be expected to predict:

    * ``[...]`` - text lost and restored by the editor
    * ``(...)`` - expanded abbreviation
    * ``<...>`` / ``{...}`` - editorial correction / deletion
    * ``+`` and ``.`` - illegible characters

    With ``expand_epigraphic=True`` we keep the letters inside those brackets
    and drop the brackets themselves, which scores the model on the reading a
    human epigrapher would produce. The thesis must state this explicitly:
    scoring against raw markup inflates CER by 10-20 points for reasons that
    have nothing to do with recognition quality.
    """
    if text is None:
        return ""
    out = str(text)

    if expand_epigraphic:
        out = re.sub(r"[\[\]\(\)\{\}<>]", "", out)
        out = out.replace("+", "").replace("|", " ")

    if strip_accents:
        out = unicodedata.normalize("NFKD", out)
        out = "".join(ch for ch in out if not unicodedata.combining(ch))

    if lowercase:
        out = out.lower()

    if remove_punctuation:
        out = re.sub(r"[^\w\s]", "", out)

    if collapse_whitespace:
        out = re.sub(r"\s+", " ", out).strip()
    return out


def character_error_rate(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """CER for a single pair. An empty reference yields 0.0 or 1.0, never NaN."""
    if normalize:
        reference = normalize_transliteration(reference)
        hypothesis = normalize_transliteration(hypothesis)
    if len(reference) == 0:
        return 0.0 if len(hypothesis) == 0 else 1.0
    return levenshtein(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """WER for a single pair, on whitespace-split tokens."""
    if normalize:
        reference = normalize_transliteration(reference)
        hypothesis = normalize_transliteration(hypothesis)
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    return levenshtein(ref_words, hyp_words) / len(ref_words)


def corpus_cer(
    references: Sequence[str], hypotheses: Sequence[str], normalize: bool = True
) -> float:
    """Corpus-level CER: total edits / total reference characters."""
    _check_pairs(references, hypotheses)
    edits = 0
    length = 0
    for ref, hyp in zip(references, hypotheses):
        if normalize:
            ref = normalize_transliteration(ref)
            hyp = normalize_transliteration(hyp)
        edits += levenshtein(ref, hyp)
        length += len(ref)
    return edits / length if length else 0.0


def corpus_wer(
    references: Sequence[str], hypotheses: Sequence[str], normalize: bool = True
) -> float:
    """Corpus-level WER: total word edits / total reference words."""
    _check_pairs(references, hypotheses)
    edits = 0
    length = 0
    for ref, hyp in zip(references, hypotheses):
        if normalize:
            ref = normalize_transliteration(ref)
            hyp = normalize_transliteration(hyp)
        ref_words, hyp_words = ref.split(), hyp.split()
        edits += levenshtein(ref_words, hyp_words)
        length += len(ref_words)
    return edits / length if length else 0.0


def evaluate_transcriptions(
    references: Sequence[str], hypotheses: Sequence[str], normalize: bool = True
) -> Dict[str, float]:
    """Full report: corpus and per-sample CER/WER plus exact-match accuracy."""
    _check_pairs(references, hypotheses)
    per_cer: List[float] = [
        character_error_rate(r, h, normalize) for r, h in zip(references, hypotheses)
    ]
    per_wer: List[float] = [
        word_error_rate(r, h, normalize) for r, h in zip(references, hypotheses)
    ]
    exact = [
        float(
            normalize_transliteration(r) == normalize_transliteration(h)
            if normalize
            else r == h
        )
        for r, h in zip(references, hypotheses)
    ]
    n = max(len(per_cer), 1)
    return {
        "cer": corpus_cer(references, hypotheses, normalize),
        "wer": corpus_wer(references, hypotheses, normalize),
        "cer_per_sample_mean": sum(per_cer) / n,
        "wer_per_sample_mean": sum(per_wer) / n,
        "exact_match": sum(exact) / n,
        "n_samples": float(len(per_cer)),
    }


def _check_pairs(references: Sequence[str], hypotheses: Sequence[str]) -> None:
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Got {len(references)} references but {len(hypotheses)} hypotheses."
        )
