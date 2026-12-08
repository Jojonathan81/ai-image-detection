"""Training & evaluasi Baseline Klasik (Statistik Warna + 2D FFT + SVM).

Contoh pemakaian:
    python -m src.models.baseline_svm.train_svm --data-dir data/genimage --run-name baseline_svm_default
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.augmentations import apply_jpeg_compression
from src.data.dataset import load_genimage_records
from src.evaluation.metrics import (
    compute_binary_metrics,
    evaluate_per_generator,
    save_metrics_json,
    save_predictions_csv,
)
from src.models.baseline_svm.model import BaselineSVMDetector, extract_handcrafted_features


def build_feature_matrix(
    records: list[dict],
    preprocess_mode: str = "crop",
    img_size: int = 224,
    eval_jpeg_quality: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Ekstrak fitur handcrafted untuk seluruh record dan ukur waktu rata-rata per gambar."""
    feats = []
    labels = []
    t0 = time.perf_counter()
    for rec in records:
        img = Image.open(rec["path"]).convert("RGB")
        if eval_jpeg_quality is not None:
            img = apply_jpeg_compression(img, eval_jpeg_quality)
        feats.append(extract_handcrafted_features(img, preprocess_mode=preprocess_mode, img_size=img_size))
        labels.append(rec["label"])
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / max(1, len(records))) * 1000.0
    return np.vstack(feats), np.asarray(labels, dtype=int), ms_per_img


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluasi Baseline SVM.")
    parser.add_argument("--data-dir", type=str, default="data/genimage")
    parser.add_argument("--preprocess-mode", type=str, default="crop", choices=["crop", "resize"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-jpeg-quality", type=int, default=None)
    parser.add_argument("--run-name", type=str, default="baseline_svm_default")
    args = parser.parse_args()

    print(f"[SVM] Memuat data dari {args.data_dir} (mode={args.preprocess_mode})...")
    train_rec = load_genimage_records(args.data_dir, "train")
    val_rec = load_genimage_records(args.data_dir, "val")
    test_rec = load_genimage_records(args.data_dir, "test")

    X_train, y_train, _ = build_feature_matrix(train_rec, args.preprocess_mode, args.img_size)
    X_val, y_val, _ = build_feature_matrix(val_rec, args.preprocess_mode, args.img_size)
    X_test, y_test, feat_ms = build_feature_matrix(
        test_rec, args.preprocess_mode, args.img_size, eval_jpeg_quality=args.eval_jpeg_quality
    )

    print(f"[SVM] Melatih RBF-SVM pada {len(y_train)} sampel ({X_train.shape[1]} fitur)...")
    model = BaselineSVMDetector(C=args.C, kernel="rbf", random_state=args.seed)
    t_fit = time.perf_counter()
    model.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t_fit

    val_probs = model.predict_proba(X_val)
    val_metrics = compute_binary_metrics(y_val, val_probs)

    t_inf = time.perf_counter()
    test_probs = model.predict_proba(X_test)
    inf_ms = ((time.perf_counter() - t_inf) / max(1, len(y_test))) * 1000.0 + feat_ms

    test_preds = []
    for rec, prob in zip(test_rec, test_probs):
        test_preds.append(
            {
                "rel_path": rec["rel_path"],
                "label": rec["label"],
                "generator": rec["generator"],
                "condition": f"jpeg_q{args.eval_jpeg_quality}" if args.eval_jpeg_quality else rec["condition"],
                "prob_fake": round(float(prob), 6),
                "pred": int(prob >= 0.5),
            }
        )

    ckpt_path = Path("experiments/checkpoints") / f"{args.run_name}.joblib"
    model.save(ckpt_path)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)

    summary = {
        "run_name": args.run_name,
        "model": "baseline_svm",
        "config": vars(args),
        "train_time_sec": round(fit_sec, 2),
        "inference_ms_per_image": round(inf_ms, 3),
        "checkpoint_size_mb": ckpt_mb,
        "val_metrics": val_metrics,
        "test_overall": compute_binary_metrics(y_test, test_probs),
        "test_per_generator": evaluate_per_generator(test_preds),
    }

    res_dir = Path("experiments/results") / args.run_name
    save_metrics_json(summary, res_dir / "metrics.json")
    save_predictions_csv(test_preds, res_dir / "test_predictions.csv")

    print(f"[SVM] Selesai! Val AUC={val_metrics['auc_roc']} | Test Overall AUC={summary['test_overall']['auc_roc']}")
    print(f"[SVM] Hasil disimpan di {res_dir}")


if __name__ == "__main__":
    main()
