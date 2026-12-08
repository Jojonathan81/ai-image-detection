"""Metrik evaluasi sesuai proposal (halaman 8):
- Accuracy terpisah untuk kelas asli (real) dan kelas AI (fake)
- Precision, Recall, F1
- AUC-ROC dan Average Precision (AP)
- Confusion Matrix (TN, FP, FN, TP)
- Breakdown per generator & per kondisi kompresi + penurunan performa (Delta)
- Ekspor prediksi per gambar (CSV) untuk bahan error analysis
"""

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> dict:
    """Hitung semua metrik klasifikasi biner (0 = real, 1 = AI/fake)."""
    y_true = np.asarray(list(y_true), dtype=int)
    y_prob = np.asarray(list(y_prob), dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc_real = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    acc_fake = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    acc_overall = float(accuracy_score(y_true, y_pred))

    has_both_classes = len(np.unique(y_true)) == 2
    auc_roc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else None
    ap = float(average_precision_score(y_true, y_prob)) if has_both_classes else None

    return {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "acc_overall": round(acc_overall, 4),
        "acc_real": round(acc_real, 4) if acc_real is not None else None,
        "acc_fake": round(acc_fake, 4) if acc_fake is not None else None,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc_roc": round(auc_roc, 4) if auc_roc is not None else None,
        "average_precision": round(ap, 4) if ap is not None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_per_generator(predictions: list[dict], threshold: float = 0.5) -> dict:
    """Evaluasi performa setiap generator AI (dipasangkan dengan kelas Real di split yang sama)."""
    real_rows = [r for r in predictions if r["label"] == 0]
    generators = sorted({r["generator"] for r in predictions if r["label"] == 1})

    per_gen = {}
    for gen in generators:
        fake_rows = [r for r in predictions if r["label"] == 1 and r["generator"] == gen]
        subset = real_rows + fake_rows
        y_true = [r["label"] for r in subset]
        y_prob = [r["prob_fake"] for r in subset]
        per_gen[gen] = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    return per_gen


def compute_robustness_delta(baseline_metric: float | None, degraded_metric: float | None) -> float | None:
    """Hitung penurunan performa (Delta = degraded - baseline; nilai negatif berarti turun)."""
    if baseline_metric is None or degraded_metric is None:
        return None
    return round(float(degraded_metric - baseline_metric), 4)


def save_predictions_csv(predictions: list[dict], out_path: str | Path) -> None:
    """Simpan prediksi per gambar ke CSV untuk error analysis."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["rel_path", "label", "generator", "condition", "prob_fake", "pred"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in predictions:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def save_metrics_json(metrics: dict, out_path: str | Path) -> None:
    """Simpan ringkasan metrik & konfigurasi eksperimen ke JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
