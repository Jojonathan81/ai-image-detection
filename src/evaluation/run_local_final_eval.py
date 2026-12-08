"""Script evaluasi lokal lengkap (1 perintah) untuk Sinkronisasi 1.

Menjalankan seluruh checklist evaluasi final di lokal (GPU/CPU):
1. Cek pixel-level: bandingkan gambar original vs Instagram vs WhatsApp.
2. Kalibrasi threshold di VALIDATION SET (bukan di test set!).
3. Evaluasi GenImage Test (termasuk Balanced Accuracy & per-generator AUC).
4. Evaluasi E3 JPEG sintetis (Q=90, 70, 50, 30) & Real-World (Original, WA, IG)
   lengkap dengan 95% Bootstrap Confidence Interval untuk AUC.
5. Plot kurva training vs validation (loss & val_auc per epoch).
6. Ekspor 1 file CSV & JSON tabel angka final ke experiments/results/final_metrics_summary.csv.

Cara menjalankan dari folder AI_Detection_Image/:
    python -m src.evaluation.run_local_final_eval --num-workers 0
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import (
    ImageRecordDataset,
    build_transforms,
    load_genimage_records,
    load_real_world_records,
)
from src.evaluation.metrics import (
    compute_binary_metrics,
    compute_robustness_delta,
    evaluate_per_generator,
    save_metrics_json,
    save_predictions_csv,
)
from src.models import build_dl_model
from src.train import evaluate_loader

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "experiments" / "checkpoints"
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "docs" / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Daftar model DL yang dicek otomatis (hanya yang checkpoint-nya ada yang dievaluasi)
RUN_SPECS = [
    ("e1_resnet50_default", "resnet50", "crop", False),
    ("e1_univfd_default", "univfd", "crop", False),
    ("e1_npr_default", "npr", "crop", False),
    ("e4_resnet50_aug", "resnet50", "crop", False),
    ("e4_univfd_aug", "univfd", "crop", False),
    ("e4_npr_aug", "npr", "crop", False),
    ("e5_npr_resize", "npr", "resize", False),
    ("e5_univfd_resize", "univfd", "resize", False),
    ("univfd_v2_calibrated", "univfd", "crop", True),
]


def check_pixel_differences(rw_root: Path) -> dict:
    """Bandingkan piksel original vs Instagram & WhatsApp untuk mengecek bug Delta=0.0000."""
    report = {}
    for cls in ("real", "ai"):
        orig_dir = rw_root / "original" / cls
        if not orig_dir.exists():
            continue
        orig_files = sorted(p for p in orig_dir.iterdir() if p.is_file() and p.name != ".gitkeep")
        orig_arrays = [np.asarray(Image.open(p).convert("RGB"), dtype=np.int16) for p in orig_files]

        for cond in ("instagram", "whatsapp"):
            c_dir = rw_root / cond / cls
            if not c_dir.exists():
                continue
            c_files = sorted(p for p in c_dir.iterdir() if p.is_file() and p.name != ".gitkeep")
            exact_pixel_matches = 0
            maes = []
            for p in c_files:
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)
                # Cari pasangan dengan shape sama dan MAE terkecil (karena nama file WA/IG berbeda)
                best_mae = None
                for o_arr in orig_arrays:
                    if o_arr.shape == arr.shape:
                        mae = float(np.abs(o_arr - arr).mean())
                        if best_mae is None or mae < best_mae:
                            best_mae = mae
                if best_mae is not None:
                    maes.append(best_mae)
                    if best_mae == 0.0:
                        exact_pixel_matches += 1
            report[f"{cond}_{cls}"] = {
                "n_files": len(c_files),
                "n_same_shape_compared": len(maes),
                "exact_pixel_identical": exact_pixel_matches,
                "mean_min_pixel_mae": round(float(np.mean(maes)), 4) if maes else None,
            }
    return report


def find_val_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Pilih threshold terbaik di VALIDATION SET berdasarkan Balanced Accuracy tertinggi."""
    best_thr, best_bal = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        acc_r = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc_f = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        bal = 0.5 * (acc_r + acc_f)
        if bal > best_bal:
            best_bal = bal
            best_thr = float(thr)
    return round(best_thr, 3), round(float(best_bal), 4)


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Hitung 95% Bootstrap Confidence Interval untuk AUC-ROC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def metrics_at_threshold(preds: list[dict], thr: float) -> dict:
    y_true = np.array([r["label"] for r in preds], dtype=int)
    y_prob = np.array([r["prob_fake"] for r in preds], dtype=float)
    m = compute_binary_metrics(y_true, y_prob, threshold=thr)
    acc_r = m["acc_real"] if m["acc_real"] is not None else 0.0
    acc_f = m["acc_fake"] if m["acc_fake"] is not None else 0.0
    m["balanced_acc"] = round(0.5 * (acc_r + acc_f), 4)
    return m


def plot_training_curves() -> None:
    """Plot kurva training vs validation (loss & AUC-ROC per epoch) dari seluruh metrics.json."""
    runs = []
    for p in sorted(RES_DIR.glob("*/metrics.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("history"):
            runs.append(d)
    if not runs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    cmap = plt.get_cmap("tab10")
    for idx, d in enumerate(runs):
        color = cmap(idx % 10)
        hist = d["history"]
        epochs = [h["epoch"] for h in hist]
        name = d["run_name"]

        t_losses = [h["train_loss"] for h in hist]
        axes[0].plot(epochs, t_losses, color=color, linestyle="-", marker="o", markersize=4, linewidth=1.6, label=f"{name} (train)")
        if all("val_loss" in h for h in hist):
            v_losses = [h["val_loss"] for h in hist]
            axes[0].plot(epochs, v_losses, color=color, linestyle="--", marker="x", markersize=4, linewidth=1.4, label=f"{name} (val)")

        if all("train_auc" in h for h in hist):
            t_aucs = [h["train_auc"] for h in hist]
            axes[1].plot(epochs, t_aucs, color=color, linestyle="-", marker="o", markersize=4, linewidth=1.6, label=f"{name} (train)")
        v_aucs = [h["val_auc"] for h in hist]
        axes[1].plot(epochs, v_aucs, color=color, linestyle="--", marker="s", markersize=4, linewidth=1.4, label=f"{name} (val)")

    axes[0].set_title("Training vs Validation Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].set_title("Training vs Validation AUC-ROC per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=7, ncol=2)

    fig.tight_layout()
    out_fig = FIG_DIR / "fig_training_curves.png"
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"[Plot] Kurva training disimpan di {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi lokal lengkap (E3, Val Threshold, BalAcc, Bootstrap CI).")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "genimage"))
    parser.add_argument("--rw-dir", type=str, default=str(ROOT / "data" / "real_world_testset"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== EVALUASI LOKAL FINAL | Device={device} ===")

    # 1. Cek piksel original vs Instagram & WhatsApp
    rw_root = Path(args.rw_dir)
    if rw_root.exists():
        px_check = check_pixel_differences(rw_root)
        save_metrics_json(px_check, RES_DIR / "instagram_pixel_check.json")
        print("\n[1] Cek Piksel Original vs Instagram/WhatsApp:")
        for k, v in px_check.items():
            print(f"  {k:16s}: {v}")

    val_records = load_genimage_records(args.data_dir, "val")
    test_records = load_genimage_records(args.data_dir, "test")

    summary_rows = []
    full_summary = {}

    # Sertakan Baseline SVM jika hasil metrics.json sudah ada
    svm_json = RES_DIR / "baseline_svm_default" / "metrics.json"
    if svm_json.exists():
        d_svm = json.loads(svm_json.read_text(encoding="utf-8"))
        t = d_svm["test_overall"]
        bal = round(0.5 * (t["acc_real"] + t["acc_fake"]), 4)
        summary_rows.append({
            "run_name": "baseline_svm_default",
            "model": "baseline_svm",
            "val_opt_thr": 0.50,
            "gen_acc_at_val_thr": t["acc_overall"],
            "gen_bal_acc_at_val_thr": bal,
            "gen_acc_real": t["acc_real"],
            "gen_acc_fake": t["acc_fake"],
            "gen_auc": t["auc_roc"],
            "train_time_sec": d_svm.get("train_time_sec"),
            "inference_ms_img": d_svm.get("inference_ms_per_image"),
            "ckpt_mb": d_svm.get("checkpoint_size_mb"),
        })

    # 2. Evaluasi setiap model DL yang checkpoint-nya tersedia
    for run_name, model_name, prep_mode, norm_feat in RUN_SPECS:
        ckpt_path = CKPT_DIR / f"{run_name}_best.pt"
        if not ckpt_path.exists():
            print(f"\n[Skip] Checkpoint tidak ditemukan: {ckpt_path.name}")
            continue

        print(f"\n=== Mengevaluasi {run_name} ({model_name}, mode={prep_mode}, norm={norm_feat}) ===")
        kwargs = {"normalize_features": norm_feat} if model_name == "univfd" else {}
        model = build_dl_model(model_name, **kwargs).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # A. Kalibrasi threshold di VALIDATION SET (is_train=False -> TANPA augmentasi)
        val_tf = build_transforms(model_name, is_train=False, preprocess_mode=prep_mode)
        val_loader = DataLoader(ImageRecordDataset(val_records, transform=val_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        _, val_preds, _ = evaluate_loader(model, val_loader, device)
        val_y = np.array([r["label"] for r in val_preds], dtype=int)
        val_p = np.array([r["prob_fake"] for r in val_preds], dtype=float)
        val_opt_thr, val_bal_acc = find_val_optimal_threshold(val_y, val_p)
        print(f"  [Val] Optimal threshold={val_opt_thr:.3f} (Val Balanced Acc={val_bal_acc:.4f})")

        # B. Evaluasi GenImage Test + JPEG Sintetis (E3)
        jpeg_results = {}
        base_auc = None
        gen_test_at_val_thr = None
        gen_per_gen = None

        for q in (None, 90, 70, 50, 30):
            label = "original" if q is None else f"jpeg_q{q}"
            tf = build_transforms(model_name, is_train=False, preprocess_mode=prep_mode, eval_jpeg_quality=q)
            loader = DataLoader(ImageRecordDataset(test_records, transform=tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
            _, preds, _ = evaluate_loader(model, loader, device, condition_override=label)
            m_valthr = metrics_at_threshold(preds, val_opt_thr)
            if q is None:
                base_auc = m_valthr["auc_roc"]
                gen_test_at_val_thr = m_valthr
                gen_per_gen = evaluate_per_generator(preds, threshold=val_opt_thr)
            m_valthr["delta_auc_vs_original"] = compute_robustness_delta(base_auc, m_valthr["auc_roc"])
            jpeg_results[label] = m_valthr
            save_predictions_csv(preds, RES_DIR / run_name / f"e3_{label}_predictions.csv")
            print(f"  [JPEG {label:8s}] AUC={m_valthr['auc_roc']:.4f} (Delta={m_valthr['delta_auc_vs_original']:+.4f}) | BalAcc@val_thr={m_valthr['balanced_acc']:.4f}")

        # C. Evaluasi Real-World Test Set (Original, WhatsApp, Instagram) + 95% Bootstrap CI
        rw_results = {}
        rw_base_auc = None
        for cond in ("original", "whatsapp", "instagram"):
            rw_recs = load_real_world_records(rw_root, condition=cond)
            if not rw_recs:
                continue
            tf = build_transforms(model_name, is_train=False, preprocess_mode=prep_mode)
            loader = DataLoader(ImageRecordDataset(rw_recs, transform=tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
            _, preds, _ = evaluate_loader(model, loader, device, condition_override=cond)
            m_valthr = metrics_at_threshold(preds, val_opt_thr)
            y_t = np.array([r["label"] for r in preds], dtype=int)
            y_p = np.array([r["prob_fake"] for r in preds], dtype=float)
            ci_lo, ci_hi = bootstrap_auc_ci(y_t, y_p, n_boot=args.n_boot, seed=42)
            m_valthr["auc_ci95"] = [ci_lo, ci_hi]
            if cond == "original":
                rw_base_auc = m_valthr["auc_roc"]
            m_valthr["delta_auc_vs_original"] = compute_robustness_delta(rw_base_auc, m_valthr["auc_roc"])
            rw_results[cond] = m_valthr
            save_predictions_csv(preds, RES_DIR / run_name / f"realworld_{cond}_predictions.csv")
            print(f"  [RW {cond:9s}] AUC={m_valthr['auc_roc']:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}]) | BalAcc@val_thr={m_valthr['balanced_acc']:.4f} (R={m_valthr['acc_real']:.2f}, F={m_valthr['acc_fake']:.2f})")

        save_metrics_json(
            {"run_name": run_name, "val_opt_thr": val_opt_thr, "jpeg_synthetic": jpeg_results, "real_world": rw_results},
            RES_DIR / run_name / "e3_robustness_final.json",
        )

        # Ambil metadata training (train_time, params, inference_ms, ckpt_mb) dari metrics.json jika ada
        m_meta = {}
        m_json = RES_DIR / run_name / "metrics.json"
        if m_json.exists():
            m_meta = json.loads(m_json.read_text(encoding="utf-8"))

        row = {
            "run_name": run_name,
            "model": model_name,
            "val_opt_thr": val_opt_thr,
            "gen_acc_at_val_thr": gen_test_at_val_thr["acc_overall"],
            "gen_bal_acc_at_val_thr": gen_test_at_val_thr["balanced_acc"],
            "gen_acc_real": gen_test_at_val_thr["acc_real"],
            "gen_acc_fake": gen_test_at_val_thr["acc_fake"],
            "gen_auc": gen_test_at_val_thr["auc_roc"],
            "jpeg_q90_auc": jpeg_results["jpeg_q90"]["auc_roc"],
            "jpeg_q70_auc": jpeg_results["jpeg_q70"]["auc_roc"],
            "jpeg_q50_auc": jpeg_results["jpeg_q50"]["auc_roc"],
            "jpeg_q30_auc": jpeg_results["jpeg_q30"]["auc_roc"],
            "rw_orig_auc": rw_results.get("original", {}).get("auc_roc"),
            "rw_orig_ci95": str(rw_results.get("original", {}).get("auc_ci95")),
            "rw_wa_auc": rw_results.get("whatsapp", {}).get("auc_roc"),
            "rw_wa_ci95": str(rw_results.get("whatsapp", {}).get("auc_ci95")),
            "rw_wa_bal_acc_at_val_thr": rw_results.get("whatsapp", {}).get("balanced_acc"),
            "rw_ig_auc": rw_results.get("instagram", {}).get("auc_roc"),
            "rw_ig_ci95": str(rw_results.get("instagram", {}).get("auc_ci95")),
            "params_total": m_meta.get("parameters", {}).get("total"),
            "params_trainable": m_meta.get("parameters", {}).get("trainable"),
            "train_time_sec": m_meta.get("train_time_sec"),
            "inference_ms_img": m_meta.get("inference_ms_per_image"),
            "ckpt_mb": m_meta.get("checkpoint_size_mb"),
        }
        summary_rows.append(row)
        full_summary[run_name] = {
            "val_opt_thr": val_opt_thr,
            "genimage_test_at_val_thr": gen_test_at_val_thr,
            "genimage_per_generator": gen_per_gen,
            "jpeg_synthetic": jpeg_results,
            "real_world": rw_results,
        }

    # 3. Simpan 1 file CSV & JSON final + plot kurva training
    df_final = pd.DataFrame(summary_rows)
    csv_out = RES_DIR / "final_metrics_summary.csv"
    df_final.to_csv(csv_out, index=False)
    save_metrics_json(full_summary, RES_DIR / "final_metrics_summary.json")
    plot_training_curves()

    print(f"\n=== SELESAI! Tabel final tersimpan di: {csv_out} ===")
    print(df_final[["run_name", "val_opt_thr", "gen_bal_acc_at_val_thr", "gen_auc", "jpeg_q30_auc", "rw_orig_auc", "rw_wa_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
