"""Analisis hasil seluruh eksperimen (RQ1-RQ4, E5) dan ekspor grafik untuk laporan."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES_ROOT = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "docs" / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_all_metrics():
    metrics = {}
    for p in sorted(RES_ROOT.glob("*/metrics.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        metrics[d["run_name"]] = d
    robust = {}
    for p in sorted(RES_ROOT.glob("*/e3_robustness.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        robust[d["run_name"]] = d
    return metrics, robust


def print_summary(metrics: dict, robust: dict) -> None:
    print("=== 1. RINGKASAN TEST OVERALL & PER GENERATOR ===")
    cols = [
        "run_name", "acc_overall", "acc_real", "acc_fake", "f1", "auc_roc",
        "SD15", "Midjourney", "ADM", "BigGAN", "GLIDE", "VQDM", "Wukong",
        "ms_img", "ckpt_mb",
    ]
    rows = []
    for name, d in metrics.items():
        t = d["test_overall"]
        pg = d["test_per_generator"]
        rows.append({
            "run_name": name,
            "acc_overall": t["acc_overall"],
            "acc_real": t["acc_real"],
            "acc_fake": t["acc_fake"],
            "f1": t["f1"],
            "auc_roc": t["auc_roc"],
            "SD15": pg["SD15"]["auc_roc"],
            "Midjourney": pg["Midjourney"]["auc_roc"],
            "ADM": pg["ADM"]["auc_roc"],
            "BigGAN": pg["BigGAN"]["auc_roc"],
            "GLIDE": pg["GLIDE"]["auc_roc"],
            "VQDM": pg["VQDM"]["auc_roc"],
            "Wukong": pg["Wukong"]["auc_roc"],
            "ms_img": d.get("inference_ms_per_image"),
            "ckpt_mb": d.get("checkpoint_size_mb"),
        })
    df = pd.DataFrame(rows)[cols]
    print(df.to_string(index=False))

    print("\n=== 2. E3 ROBUSTNESS: JPEG SINTETIS (AUC & DELTA) ===")
    j_rows = []
    for name, d in robust.items():
        j = d["jpeg_synthetic"]
        row = {"run_name": name}
        for k in ["original", "jpeg_q90", "jpeg_q70", "jpeg_q50", "jpeg_q30"]:
            row[k] = f"{j[k]['auc_roc']:.4f} ({j[k]['delta_auc_vs_original']:+.4f})"
        j_rows.append(row)
    print(pd.DataFrame(j_rows).to_string(index=False))

    print("\n=== 3. E3 ROBUSTNESS: REAL-WORLD TESTSET (ORIGINAL vs WA vs IG) ===")
    rw_rows = []
    for name, d in robust.items():
        rw = d["real_world"]
        row = {"run_name": name}
        for k in ["original", "whatsapp", "instagram"]:
            if k in rw:
                m = rw[k]
                row[f"{k}_auc"] = m["auc_roc"]
                row[f"{k}_acc"] = f"{m['acc_overall']:.3f} (R={m['acc_real']:.2f},F={m['acc_fake']:.2f})"
                row[f"{k}_delta"] = m["delta_auc_vs_original"]
        rw_rows.append(row)
    print(pd.DataFrame(rw_rows).to_string(index=False))


def generate_figures(metrics: dict, robust: dict) -> None:
    # Fig 1: Per-generator AUC comparison (Baseline SVM vs E1 ResNet50, UnivFD, NPR)
    gens = ["SD15", "Wukong", "GLIDE", "Midjourney", "VQDM", "ADM", "BigGAN"]
    runs_e1 = [
        ("baseline_svm_default", "Baseline SVM"),
        ("e1_resnet50_default", "ResNet-50 (E1)"),
        ("e1_univfd_default", "UnivFD (E1)"),
        ("e1_npr_default", "NPR (E1)"),
    ]
    x = np.arange(len(gens))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (rkey, label) in enumerate(runs_e1):
        if rkey not in metrics:
            continue
        vals = [metrics[rkey]["test_per_generator"][g]["auc_roc"] for g in gens]
        ax.bar(x + (i - 1.5) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(gens)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC-ROC")
    ax.set_title("Generalisasi Lintas Generator (RQ1 & RQ3): E1 Default")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_cross_generator_auc.png", dpi=150)
    plt.close(fig)

    # Fig 2: JPEG Synthetic Compression Robustness (E1 vs E4)
    q_keys = ["original", "jpeg_q90", "jpeg_q70", "jpeg_q50", "jpeg_q30"]
    q_labels = ["Original", "Q=90", "Q=70", "Q=50", "Q=30"]
    fig, ax = plt.subplots(figsize=(9, 5))
    style_map = {
        "e1_resnet50_default": ("ResNet-50 (No Aug)", "--", "o"),
        "e1_univfd_default": ("UnivFD (No Aug)", "--", "s"),
        "e1_npr_default": ("NPR (No Aug)", "--", "^"),
        "e4_resnet50_aug": ("ResNet-50 (+Aug)", "-", "o"),
        "e4_univfd_aug": ("UnivFD (+Aug)", "-", "s"),
        "e4_npr_aug": ("NPR (+Aug)", "-", "^"),
    }
    for rkey, (label, ls, marker) in style_map.items():
        if rkey not in robust:
            continue
        vals = [robust[rkey]["jpeg_synthetic"][k]["auc_roc"] for k in q_keys]
        ax.plot(q_labels, vals, linestyle=ls, marker=marker, linewidth=2, label=label)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("AUC-ROC")
    ax.set_xlabel("Tingkat Kompresi JPEG Sintetis")
    ax.set_title("Robustness terhadap Kompresi JPEG Sintetis (RQ2 & RQ4)")
    ax.legend(ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_jpeg_robustness.png", dpi=150)
    plt.close(fig)

    # Fig 3: Real-world Test Set (Original vs WhatsApp vs Instagram)
    conds = ["original", "whatsapp", "instagram"]
    cond_labels = ["Original (PNG)", "WhatsApp (JPEG)", "Instagram"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(conds))
    rkeys = [k for k in style_map if k in robust]
    w = 0.13
    for i, rkey in enumerate(rkeys):
        vals = [robust[rkey]["real_world"][c]["auc_roc"] for c in conds]
        ax.bar(x + (i - (len(rkeys) - 1) / 2) * w, vals, w, label=style_map[rkey][0])
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylim(0.3, 1.05)
    ax.set_ylabel("AUC-ROC")
    ax.set_title("Evaluasi Test Set Kondisi Nyata: Original vs WhatsApp vs Instagram (RQ2 & RQ4)")
    ax.legend(ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_realworld_wa_ig.png", dpi=150)
    plt.close(fig)
    print(f"\nGrafik tersimpan di {FIG_DIR}")


if __name__ == "__main__":
    m, r = load_all_metrics()
    print_summary(m, r)
    generate_figures(m, r)
