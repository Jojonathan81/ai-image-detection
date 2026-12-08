"""Kalibrasi threshold & Error Analysis untuk laporan dan pemilihan threshold aplikasi web.

Menghasilkan:
- Rekomendasi threshold berdasarkan trade-off False Positive (foto asli dituduh AI) vs False Negative (gambar AI lolos)
- Analisis pola kegagalan per generator, per tingkat kompresi, dan pergeseran distribusi probabilitas
- Daftar top False Positive & False Negative untuk inspeksi visual
- Grafik fig4_threshold_tradeoff.png dan fig5_confusion_matrices.png di docs/report/figures/
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
RES_ROOT = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "docs" / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def sweep_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    rows = []
    for thr in np.linspace(0.05, 0.95, 91):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        acc_real = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc_fake = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
        bal_acc = 0.5 * (acc_real + acc_fake)
        rows.append({
            "threshold": round(float(thr), 3),
            "acc_real": round(float(acc_real), 4),
            "acc_fake": round(float(acc_fake), 4),
            "fpr": round(float(fpr), 4),
            "balanced_acc": round(float(bal_acc), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
    return pd.DataFrame(rows)


def pick_recommended_thresholds(df_sweep: pd.DataFrame) -> dict:
    # 1. Default 0.50
    def_row = df_sweep.iloc[(df_sweep["threshold"] - 0.50).abs().argsort().iloc[0]].to_dict()
    # 2. Best Balanced Accuracy (Youden's J)
    bal_row = df_sweep.sort_values(["balanced_acc", "acc_real"], ascending=False).iloc[0].to_dict()
    # 3. Low-FP Conservative (FPR <= 15%, maximalkan recall AI) -> minimalkan salah tuduh foto asli
    low_fp = df_sweep[df_sweep["fpr"] <= 0.15]
    if len(low_fp) > 0:
        cons_row = low_fp.sort_values(["recall", "acc_real"], ascending=False).iloc[0].to_dict()
    else:
        cons_row = df_sweep.sort_values(["fpr", "recall"], ascending=[True, False]).iloc[0].to_dict()
    return {"default_0.50": def_row, "balanced_optimal": bal_row, "conservative_low_fp": cons_row}


def analyze_prob_shift(run_name: str) -> list[dict]:
    """Lacak pergeseran rata-rata prob_fake untuk kelas Real vs AI di berbagai kompresi."""
    run_dir = RES_ROOT / run_name
    conds = [
        ("genimage_orig", "e3_original_predictions.csv"),
        ("genimage_q90", "e3_jpeg_q90_predictions.csv"),
        ("genimage_q70", "e3_jpeg_q70_predictions.csv"),
        ("genimage_q50", "e3_jpeg_q50_predictions.csv"),
        ("genimage_q30", "e3_jpeg_q30_predictions.csv"),
        ("realworld_orig", "realworld_original_predictions.csv"),
        ("realworld_wa", "realworld_whatsapp_predictions.csv"),
    ]
    out = []
    for label, fname in conds:
        p = run_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        real_mean = float(df[df["label"] == 0]["prob_fake"].mean())
        fake_mean = float(df[df["label"] == 1]["prob_fake"].mean())
        out.append({
            "condition": label,
            "mean_prob_real": round(real_mean, 4),
            "mean_prob_fake": round(fake_mean, 4),
            "separation": round(fake_mean - real_mean, 4),
        })
    return out


def analyze_realworld_sdxl_vs_sd3(run_name: str, threshold: float) -> dict:
    """Pecah performa real-world original untuk SDXL vs SD3 berdasarkan metadata.csv."""
    pred_path = RES_ROOT / run_name / "realworld_original_predictions.csv"
    meta_path = ROOT / "data" / "real_world_testset" / "metadata.csv"
    if not pred_path.exists() or not meta_path.exists():
        return {}
    df_p = pd.read_csv(pred_path)
    df_m = pd.read_csv(meta_path)
    df_p["filename"] = df_p["rel_path"].apply(lambda s: Path(str(s)).name)
    merged = df_p.merge(df_m[["filename", "source_or_generator"]], on="filename", how="left")
    res = {}
    for src, grp in merged.groupby("source_or_generator"):
        y_true = grp["label"].values
        y_pred = (grp["prob_fake"].values >= threshold).astype(int)
        acc = float((y_true == y_pred).mean())
        res[str(src)] = {
            "n": int(len(grp)),
            "acc_at_thr": round(acc, 4),
            "mean_prob_fake": round(float(grp["prob_fake"].mean()), 4),
        }
    return res


def get_top_errors(csv_path: Path, threshold: float, k: int = 5) -> dict:
    df = pd.read_csv(csv_path)
    fp = df[(df["label"] == 0) & (df["prob_fake"] >= threshold)].sort_values("prob_fake", ascending=False).head(k)
    fn = df[(df["label"] == 1) & (df["prob_fake"] < threshold)].sort_values("prob_fake", ascending=True).head(k)
    return {
        "top_fp": fp[["rel_path", "generator", "prob_fake"]].to_dict(orient="records"),
        "top_fn": fn[["rel_path", "generator", "prob_fake"]].to_dict(orient="records"),
    }


def main() -> None:
    targets = ["e1_univfd_default", "e4_univfd_aug", "e1_npr_default", "e4_npr_aug"]
    summary = {}

    print("=== 1. KALIBRASI THRESHOLD PADA REAL-WORLD WHATSAPP TEST SET ===")
    sweeps_wa = {}
    for rname in targets:
        wa_csv = RES_ROOT / rname / "realworld_whatsapp_predictions.csv"
        df = pd.read_csv(wa_csv)
        sw = sweep_thresholds(df["label"].values, df["prob_fake"].values)
        sweeps_wa[rname] = sw
        rec = pick_recommended_thresholds(sw)
        summary[rname] = {
            "whatsapp_thresholds": rec,
            "prob_shift": analyze_prob_shift(rname),
            "realworld_orig_by_source_at_balanced_thr": analyze_realworld_sdxl_vs_sd3(
                rname, rec["balanced_optimal"]["threshold"]
            ),
            "whatsapp_top_errors_at_balanced_thr": get_top_errors(
                wa_csv, rec["balanced_optimal"]["threshold"], k=5
            ),
        }
        d0 = rec["default_0.50"]
        db = rec["balanced_optimal"]
        dc = rec["conservative_low_fp"]
        print(f"\n[{rname}]")
        print(f"  Default (0.50)       : AccReal={d0['acc_real']:.2f} | AccAI={d0['acc_fake']:.2f} | BalAcc={d0['balanced_acc']:.4f} | F1={d0['f1']:.4f} | FP={d0['fp']}, FN={d0['fn']}")
        print(f"  Optimal Bal ({db['threshold']:.2f})   : AccReal={db['acc_real']:.2f} | AccAI={db['acc_fake']:.2f} | BalAcc={db['balanced_acc']:.4f} | F1={db['f1']:.4f} | FP={db['fp']}, FN={db['fn']}")
        print(f"  Low-FP <=15% ({dc['threshold']:.2f})  : AccReal={dc['acc_real']:.2f} | AccAI={dc['acc_fake']:.2f} | BalAcc={dc['balanced_acc']:.4f} | F1={dc['f1']:.4f} | FP={dc['fp']}, FN={dc['fn']}")

    print("\n=== 2. PERGESERAN PROBABILITAS (MEAN PROB_FAKE: REAL vs AI) ===")
    for rname in ["e4_univfd_aug", "e4_npr_aug", "e1_npr_default"]:
        print(f"\n[{rname}]")
        print(pd.DataFrame(summary[rname]["prob_shift"]).to_string(index=False))

    print("\n=== 3. BREAKDOWN SDXL vs SD3 (REAL-WORLD ORIGINAL, THRESHOLD BALANCED) ===")
    for rname in ["e4_univfd_aug", "e1_univfd_default", "e4_npr_aug"]:
        print(f"[{rname}] -> {summary[rname]['realworld_orig_by_source_at_balanced_thr']}")

    # Fig 4: Threshold trade-off curve for e4_univfd_aug & e4_npr_aug on WhatsApp
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, rname, title in zip(
        axes,
        ["e4_univfd_aug", "e4_npr_aug"],
        ["UnivFD (+Aug) — WhatsApp", "NPR (+Aug) — WhatsApp"],
    ):
        sw = sweeps_wa[rname]
        opt_thr = summary[rname]["whatsapp_thresholds"]["balanced_optimal"]["threshold"]
        ax.plot(sw["threshold"], sw["acc_real"], label="Acc Real (1 - FPR)", linewidth=2)
        ax.plot(sw["threshold"], sw["acc_fake"], label="Acc AI (Recall)", linewidth=2)
        ax.plot(sw["threshold"], sw["balanced_acc"], label="Balanced Acc", linestyle="--", linewidth=2)
        ax.axvline(0.5, color="gray", linestyle=":", label="Default (0.50)")
        ax.axvline(opt_thr, color="red", linestyle="-.", label=f"Optimal ({opt_thr:.2f})")
        ax.set_title(title)
        ax.set_xlabel("Decision Threshold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Score")
    fig.suptitle("Trade-off False Positive vs False Negative & Kalibrasi Threshold (WhatsApp)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_threshold_tradeoff.png", dpi=150)
    plt.close(fig)

    # Fig 5: Confusion matrices before vs after calibration for e4_univfd_aug (WhatsApp)
    rec_u = summary["e4_univfd_aug"]["whatsapp_thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, title in zip(
        axes,
        ["default_0.50", "balanced_optimal"],
        [
            "e4_univfd_aug — Threshold Default (0.50)",
            f"e4_univfd_aug — Threshold Kalibrasi ({rec_u['balanced_optimal']['threshold']:.2f})",
        ],
    ):
        r = rec_u[key]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Real", "Pred AI"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True Real", "True AI"])
        ax.set_title(title, fontsize=10)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_confusion_matrices.png", dpi=150)
    plt.close(fig)

    out_path = RES_ROOT / "error_analysis_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRingkasan tersimpan di {out_path}")
    print(f"Grafik tersimpan di {FIG_DIR / 'fig4_threshold_tradeoff.png'} & {FIG_DIR / 'fig5_confusion_matrices.png'}")


if __name__ == "__main__":
    main()
