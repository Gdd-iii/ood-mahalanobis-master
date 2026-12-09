"""Standard OOD detection evaluation metrics compatible with deep_Mahalanobis_detector."""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn import metrics as skm


METRIC_KEYS: Tuple[str, ...] = ("TNR", "AUROC", "DTACC", "AUIN", "AUOUT")
METRIC_DISPLAY_NAMES: Dict[str, str] = {
    "TNR": "TNR@TPR95",
    "AUROC": "AUROC",
    "DTACC": "Detection Acc",
    "AUIN": "AUPR-In",
    "AUOUT": "AUPR-Out",
}


def compute_ood_metrics(known_scores, novel_scores) -> Dict[str, float]:
    """Compute TNR@TPR95, AUROC, Detection Accuracy, AUPR-In, and AUPR-Out.

    Higher score values are expected to represent in-distribution samples.
    All returned values are fractions in [0.0, 1.0].
    """
    known = np.asarray(known_scores, dtype=np.float64).reshape(-1)
    novel = np.asarray(novel_scores, dtype=np.float64).reshape(-1)

    if known.size == 0 or novel.size == 0:
        raise ValueError(
            f"Both known_scores and novel_scores must be non-empty (got {known.size} and {novel.size})."
        )
    if not (np.isfinite(known).all() and np.isfinite(novel).all()):
        raise ValueError("Score arrays must contain only finite values (no NaN or Inf).")

    y_true = np.concatenate([
        np.ones(known.size, dtype=np.int64),
        np.zeros(novel.size, dtype=np.int64),
    ])
    scores = np.concatenate([known, novel])

    fpr, tpr, _ = skm.roc_curve(y_true, scores, pos_label=1)
    tnr = 1.0 - fpr

    # First point on ROC curve reaching TPR >= 0.95
    tpr95_indices = np.where(tpr >= 0.95)[0]
    tnr_at_tpr95 = float(tnr[tpr95_indices[0]]) if tpr95_indices.size > 0 else 0.0

    auroc = float(skm.roc_auc_score(y_true, scores))
    dtacc = float(np.max(0.5 * (tpr + tnr)))
    auin = float(skm.average_precision_score(y_true, scores))
    auout = float(skm.average_precision_score(1 - y_true, -scores))

    return {
        "TNR": tnr_at_tpr95,
        "AUROC": auroc,
        "DTACC": dtacc,
        "AUIN": auin,
        "AUOUT": auout,
    }


def _load_score_file(file_path: str) -> np.ndarray:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Confidence score file not found: '{file_path}'")
    values = np.loadtxt(file_path, dtype=np.float64)
    return np.atleast_1d(values).reshape(-1)


def get_curve(
    dir_name: str,
    stypes: Sequence[str] = ("Bas", "T1000"),
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
    """Load confidence files written by legacy scripts and return ROC curves & TNR@TPR95."""
    tp: Dict[str, np.ndarray] = {}
    fp: Dict[str, np.ndarray] = {}
    tnr_at_tpr95: Dict[str, float] = {}

    for stype in stypes:
        known = _load_score_file(os.path.join(dir_name, f"confidence_{stype}_In.txt"))
        novel = _load_score_file(os.path.join(dir_name, f"confidence_{stype}_Out.txt"))
        y_true = np.concatenate([
            np.ones(known.size, dtype=np.int64),
            np.zeros(novel.size, dtype=np.int64),
        ])
        scores = np.concatenate([known, novel])
        fpr, tpr, _ = skm.roc_curve(y_true, scores, pos_label=1)
        tp[stype] = tpr
        fp[stype] = fpr
        tpr95_indices = np.where(tpr >= 0.95)[0]
        tnr_at_tpr95[stype] = float(1.0 - fpr[tpr95_indices[0]]) if tpr95_indices.size > 0 else 0.0

    return tp, fp, tnr_at_tpr95


def metric(
    dir_name: str,
    stypes: Sequence[str] = ("Bas", "T1000"),
    verbose: bool = False,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute OOD metrics from `confidence_{stype}_{In,Out}.txt` files in `dir_name`."""
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for stype in stypes:
        known = _load_score_file(os.path.join(dir_name, f"confidence_{stype}_In.txt"))
        novel = _load_score_file(os.path.join(dir_name, f"confidence_{stype}_Out.txt"))
        results[stype] = {"TMP": compute_ood_metrics(known, novel)}

    if verbose:
        print_results(results, stypes=stypes)
    return results


def print_results(
    results: Dict[str, Dict[str, Dict[str, float]]],
    stypes: Optional[Sequence[str]] = None,
) -> None:
    """Pretty-print metrics matching `deep_Mahalanobis_detector` conventions."""
    keys = list(stypes) if stypes is not None else list(results.keys())
    for stype in keys:
        if stype not in results:
            continue
        for dataset_name, mdict in results[stype].items():
            print(
                f" {stype:8s} ({dataset_name}): "
                + " | ".join(
                    f"{METRIC_DISPLAY_NAMES[k]}: {mdict[k] * 100.0:6.2f}%"
                    for k in METRIC_KEYS
                )
            )


def format_markdown_table(
    rows: Iterable[Sequence[str]],
    headers: Sequence[str],
) -> str:
    """Format rows and headers into a clean GitHub-flavored Markdown table."""
    header_list = list(headers)
    row_list: List[List[str]] = [list(r) for r in rows]

    lines = [
        "| " + " | ".join(header_list) + " |",
        "| " + " | ".join(["---"] * len(header_list)) + " |",
    ]
    for row in row_list:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)
