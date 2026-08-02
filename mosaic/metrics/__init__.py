"""Evaluation metrics for both MOSAIC branches.

3D completion: Chamfer Distance (L1 and L2 variants), Earth Mover's Distance
(Sinkhorn approximation + exact Hungarian for small clouds), F-Score@tau.
Inscription: Character / Word Error Rate.
"""

from mosaic.metrics.chamfer import (
    chamfer_distance,
    chamfer_distance_l1,
    chamfer_distance_l2,
    density_aware_chamfer,
)
from mosaic.metrics.emd import earth_mover_distance, emd_exact, emd_sinkhorn
from mosaic.metrics.fscore import f_score, precision_recall
from mosaic.metrics.text import (
    character_error_rate,
    corpus_cer,
    corpus_wer,
    levenshtein,
    normalize_transliteration,
    word_error_rate,
)

__all__ = [
    "chamfer_distance",
    "chamfer_distance_l1",
    "chamfer_distance_l2",
    "density_aware_chamfer",
    "earth_mover_distance",
    "emd_exact",
    "emd_sinkhorn",
    "f_score",
    "precision_recall",
    "character_error_rate",
    "word_error_rate",
    "corpus_cer",
    "corpus_wer",
    "levenshtein",
    "normalize_transliteration",
]
