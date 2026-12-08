"""Bangun dataset training versi 2 (data/train_v2/) yang lebih besar dan beragam untuk aplikasi web.

Komposisi (total 6.000 train + 1.000 val, BEBAS data leakage dari split test):
- Dari data/genimage/train: 1.000 ImageNet Real + 1.000 SD15 AI
- Dari Defactify_Image_Dataset (split 'train'): 2.000 MS COCO Real + 2.000 AI multi-generator (SD2.1, SDXL, SD3, DALLE3, MJv6)
- Validation: 500 dari data/genimage/val + 500 dari Defactify (split 'validation')
- Test: menyalin metadata test dari data/genimage/test agar tetap kompatibel dengan src/train.py

Penggunaan (disarankan dijalankan di Google Colab agar cepat):
    python src/data/build_train_v2.py --genimage-dir data/genimage --out-dir /content/data/train_v2
"""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


def copy_existing_genimage(genimage_dir: Path, out_dir: Path, rows: list[dict]) -> None:
    """Salin data/genimage (train, val, test) ke out_dir sebagai basis dataset."""
    meta_path = genimage_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv tidak ditemukan di {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = genimage_dir / row["rel_path"]
            dst = out_dir / row["rel_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            rows.append(row)
    print(f"[v2] Berhasil menyalin {len(rows)} gambar basis dari {genimage_dir}", flush=True)


def add_defactify_split(
    hf_split: str,
    target_split: str,
    n_real: int,
    n_ai_per_gen: int,
    out_dir: Path,
    rows: list[dict],
) -> None:
    """Stream tambahan foto asli modern & AI multi-generator dari Defactify (tanpa menyentuh split 'test')."""
    if hf_split == "test":
        raise ValueError("Dilarang mengambil split 'test' Defactify untuk training/val (mencegah data leakage).")

    label_b_map = {0: "Real_COCO", 1: "SD21", 2: "SDXL", 3: "SD3", 4: "DALLE3", 5: "MidjourneyV6"}
    targets = {"Real_COCO": n_real, "SD21": n_ai_per_gen, "SDXL": n_ai_per_gen, "SD3": n_ai_per_gen, "DALLE3": n_ai_per_gen, "MidjourneyV6": n_ai_per_gen}
    counts = defaultdict(int)

    print(f"[v2] Streaming Defactify split='{hf_split}' -> '{target_split}' (target={sum(targets.values())} gambar)...", flush=True)
    ds = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split=hf_split, streaming=True)

    for sample in ds:
        im = sample.get("Image")
        if im is None:
            continue
        lb = int(sample["Label_B"])
        gen_name = label_b_map.get(lb)
        if gen_name not in targets or counts[gen_name] >= targets[gen_name]:
            if all(counts[k] >= v for k, v in targets.items()):
                break
            continue

        idx = counts[gen_name]
        is_real = gen_name == "Real_COCO"
        folder = "real_coco" if is_real else f"fake_{gen_name}"
        fname = f"defactify_{gen_name.lower()}_{idx:05d}.jpg"
        rel_path = f"{target_split}/{folder}/{fname}"
        out_path = out_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if im.mode != "RGB":
            im = im.convert("RGB")
        # Simpan JPEG kualitas tinggi (95) agar hemat disk dan cepat dibaca
        im.save(out_path, format="JPEG", quality=95)
        w, h = im.size
        rows.append({
            "split": target_split,
            "rel_path": rel_path,
            "label": "real" if is_real else "fake",
            "generator": gen_name,
            "width": w,
            "height": h,
        })
        counts[gen_name] += 1
        total_done = sum(counts.values())
        if total_done % 500 == 0 or total_done == sum(targets.values()):
            print(f"  [{target_split}] Terkumpul {total_done}/{sum(targets.values())} | {dict(counts)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun dataset train_v2 (GenImage + Defactify train/val).")
    parser.add_argument("--genimage-dir", type=str, default="data/genimage")
    parser.add_argument("--out-dir", type=str, default="data/train_v2")
    parser.add_argument("--extra-train-real", type=int, default=2000)
    parser.add_argument("--extra-train-ai-per-gen", type=int, default=400, help="400 x 5 generator = 2.000 AI")
    parser.add_argument("--extra-val-real", type=int, default=250)
    parser.add_argument("--extra-val-ai-per-gen", type=int, default=50, help="50 x 5 generator = 250 AI")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    copy_existing_genimage(Path(args.genimage_dir), out_dir, rows)
    add_defactify_split("train", "train", args.extra_train_real, args.extra_train_ai_per_gen, out_dir, rows)
    add_defactify_split("validation", "val", args.extra_val_real, args.extra_val_ai_per_gen, out_dir, rows)

    meta_out = out_dir / "metadata.csv"
    with open(meta_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "rel_path", "label", "generator", "width", "height"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[v2] Selesai! Total {len(rows)} baris metadata disimpan di {meta_out}", flush=True)


if __name__ == "__main__":
    main()
