"""Script untuk mengunduh dataset CIFAKE dan subset seimbang GenImage dari Hugging Face.

Penggunaan:
    python src/data/download_datasets.py --cifake
    python src/data/download_datasets.py --genimage
    python src/data/download_datasets.py --cifake --genimage
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def download_cifake() -> None:
    """Unduh CIFAKE (format Parquet, ~50 MB) dari Hugging Face ke data/cifake/."""
    target_dir = DATA_DIR / "cifake"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CIFAKE] Mengunduh dragonintelligence/CIFAKE-image-dataset ke {target_dir} ...")
    snapshot_download(
        repo_id="dragonintelligence/CIFAKE-image-dataset",
        repo_type="dataset",
        local_dir=str(target_dir),
    )
    print("[CIFAKE] Selesai diunduh (format Parquet, 100k train + 20k test).")


def download_genimage_subset(
    train_per_class: int = 1000,
    val_per_class: int = 250,
    test_per_generator: int = 150,
    test_real: int = 400,
) -> None:
    """Unduh subset seimbang Tiny-GenImage (streaming) ke data/genimage/.

    - Train & Val: Real vs SD14 (Stable Diffusion v1.4) dari split 'train'
    - Test (lintas generator): Real + semua generator dari split 'validation'
      sehingga tidak ada data leakage antara train/val dan test.
    """
    target_dir = DATA_DIR / "genimage"
    target_dir.mkdir(parents=True, exist_ok=True)

    gen_names = {
        0: "Real",
        1: "ADM",
        2: "BigGAN",
        3: "GLIDE",
        4: "Midjourney",
        5: "SD14",
        6: "SD15",
        7: "VQDM",
        8: "Wukong",
    }

    metadata_rows = []

    def save_image(img, split_name: str, folder_name: str, idx: int, label_str: str, gen_name: str):
        out_dir = target_dir / split_name / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{gen_name.lower()}_{idx:05d}.png"
        out_path = out_dir / filename
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(out_path)
        w, h = img.size
        metadata_rows.append(
            {
                "split": split_name,
                "rel_path": f"{split_name}/{folder_name}/{filename}",
                "label": label_str,
                "generator": gen_name,
                "width": w,
                "height": h,
            }
        )

    # 1. Stream split 'train' untuk train & val (hanya Real dan SD15)
    print("[GenImage] Streaming split 'train' (Real & SD15)...", flush=True)
    ds_train = load_dataset("TheKernel01/Tiny-GenImage", split="train", streaming=True)
    needed_train = {"Real": train_per_class + val_per_class, "SD15": train_per_class + val_per_class}
    counts = defaultdict(int)

    for sample in ds_train:
        gen_name = gen_names[int(sample["generator"])]
        if gen_name not in needed_train:
            continue
        if counts[gen_name] >= needed_train[gen_name]:
            if all(counts[k] >= v for k, v in needed_train.items()):
                break
            continue

        c = counts[gen_name]
        split_name = "train" if c < train_per_class else "val"
        label_str = "real" if gen_name == "Real" else "fake"
        folder_name = "real" if gen_name == "Real" else "fake_SD15"
        save_image(sample["image"], split_name, folder_name, c, label_str, gen_name)
        counts[gen_name] += 1

        total_done = sum(counts.values())
        if total_done % 500 == 0:
            print(f"  [train/val] Terkumpul {total_done}/{sum(needed_train.values())} gambar...", flush=True)

    print(f"  [train/val] Selesai: {dict(counts)}", flush=True)

    # 2. Stream split 'validation' untuk test lintas generator
    print("[GenImage] Streaming split 'validation' (Real + 8 generator uji)...")
    ds_val = load_dataset("TheKernel01/Tiny-GenImage", split="validation", streaming=True)
    needed_test = {name: (test_real if name == "Real" else test_per_generator) for name in gen_names.values()}
    test_counts = defaultdict(int)

    for sample in ds_val:
        gen_name = gen_names[int(sample["generator"])]
        if test_counts[gen_name] >= needed_test[gen_name]:
            if all(test_counts[k] >= v for k, v in needed_test.items()):
                break
            continue

        c = test_counts[gen_name]
        label_str = "real" if gen_name == "Real" else "fake"
        folder_name = "real" if gen_name == "Real" else f"fake_{gen_name}"
        save_image(sample["image"], "test", folder_name, c, label_str, gen_name)
        test_counts[gen_name] += 1

        total_done = sum(test_counts.values())
        if total_done % 400 == 0:
            print(f"  [test] Terkumpul {total_done}/{sum(needed_test.values())} gambar...")

    print(f"  [test] Selesai: {dict(test_counts)}")

    # 3. Simpan metadata.csv
    meta_path = target_dir / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "rel_path", "label", "generator", "width", "height"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"[GenImage] Total {len(metadata_rows)} gambar tersimpan. Metadata: {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh dataset CIFAKE dan subset GenImage.")
    parser.add_argument("--cifake", action="store_true", help="Unduh CIFAKE (~50 MB Parquet)")
    parser.add_argument("--genimage", action="store_true", help="Unduh subset seimbang Tiny-GenImage")
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=250)
    parser.add_argument("--test-per-generator", type=int, default=150)
    parser.add_argument("--test-real", type=int, default=400)
    args = parser.parse_args()

    if not args.cifake and not args.genimage:
        parser.print_help()
        return

    if args.cifake:
        download_cifake()
    if args.genimage:
        download_genimage_subset(
            train_per_class=args.train_per_class,
            val_per_class=args.val_per_class,
            test_per_generator=args.test_per_generator,
            test_real=args.test_real,
        )


if __name__ == "__main__":
    main()
