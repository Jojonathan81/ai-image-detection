"""Script training & evaluasi terpadu untuk model Deep Learning: ResNet-50, UnivFD, dan NPR.

Mendukung seluruh skenario eksperimen di proposal (Baseline, E1, E2, E3, E4, E5)
dengan seed tetap, pencatatan konfigurasi, waktu inferensi, dan ekspor prediksi per gambar.

Contoh pemakaian (di Colab / Kaggle / lokal dengan PyTorch):
    python -m src.train --model resnet50 --run-name e1_resnet50_default
    python -m src.train --model univfd   --run-name e1_univfd_default --lr 1e-3 --epochs 10
    python -m src.train --model npr      --run-name e1_npr_default --lr 2e-4 --epochs 10
    python -m src.train --model npr      --run-name e4_npr_aug --use-jpeg-blur-aug
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import ImageRecordDataset, build_transforms, load_genimage_records
from src.evaluation.metrics import (
    compute_binary_metrics,
    evaluate_per_generator,
    save_metrics_json,
    save_predictions_csv,
)
from src.models import build_dl_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    condition_override: str | None = None,
    criterion: nn.Module | None = None,
):
    model.eval()
    predictions = []
    running_loss = 0.0
    n_batches = 0
    t0 = time.perf_counter()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        if criterion is not None:
            labels_t = batch["label"].float().to(device, non_blocking=True)
            running_loss += float(criterion(logits, labels_t).item())
            n_batches += 1
        probs = torch.sigmoid(logits).cpu().numpy()

        labels = batch["label"].numpy()
        for rel_path, label, gen, cond, prob in zip(
            batch["rel_path"], labels, batch["generator"], batch["condition"], probs
        ):
            predictions.append(
                {
                    "rel_path": rel_path,
                    "label": int(label),
                    "generator": gen,
                    "condition": condition_override or cond,
                    "prob_fake": round(float(prob), 6),
                    "pred": int(prob >= 0.5),
                }
            )

    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / max(1, len(predictions))) * 1000.0
    y_true = [r["label"] for r in predictions]
    y_prob = [r["prob_fake"] for r in predictions]
    metrics = compute_binary_metrics(y_true, y_prob)
    if criterion is not None:
        metrics["loss"] = round(running_loss / max(1, n_batches), 4)
    return metrics, predictions, ms_per_img


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluasi model DL (ResNet-50, UnivFD, NPR).")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "univfd", "npr"])
    parser.add_argument("--data-dir", type=str, default="data/genimage")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--preprocess-mode", type=str, default="crop", choices=["crop", "resize"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--use-jpeg-blur-aug", action="store_true", help="Aktifkan augmentasi E4 (JPEG + Blur)")
    parser.add_argument("--eval-jpeg-quality", type=int, default=None, help="Uji kompresi sintetis E3 (mis. 70, 50)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=1.0, help="Bobot kelas AI pada BCE (<1 menghukum False Positive lebih berat)")
    parser.add_argument("--normalize-features", action="store_true", help="Aktifkan L2-normalisasi fitur CLIP (khusus UnivFD v2)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.run_name}] Model={args.model} | Device={device} | Seed={args.seed}")

    train_tf = build_transforms(
        args.model,
        is_train=True,
        preprocess_mode=args.preprocess_mode,
        img_size=args.img_size,
        use_jpeg_blur_aug=args.use_jpeg_blur_aug,
    )
    eval_tf = build_transforms(
        args.model,
        is_train=False,
        preprocess_mode=args.preprocess_mode,
        img_size=args.img_size,
        eval_jpeg_quality=args.eval_jpeg_quality,
    )

    train_ds = ImageRecordDataset(load_genimage_records(args.data_dir, "train"), transform=train_tf)
    val_ds = ImageRecordDataset(load_genimage_records(args.data_dir, "val"), transform=eval_tf)
    test_ds = ImageRecordDataset(load_genimage_records(args.data_dir, "test"), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model_kwargs = {"normalize_features": args.normalize_features} if args.model == "univfd" else {}
    model = build_dl_model(args.model, **model_kwargs).to(device)
    param_info = count_parameters(model)
    print(f"[{args.run_name}] Params: total={param_info['total']:,}, trainable={param_info['trainable']:,}")

    pos_weight_tensor = torch.tensor([args.pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_path = Path("experiments/checkpoints") / f"{args.run_name}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = -1.0
    history = []
    t_train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        train_y_true = []
        train_y_prob = []

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].float().to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1
            train_y_true.extend(batch["label"].numpy().tolist())
            train_y_prob.extend(torch.sigmoid(logits.detach()).cpu().numpy().tolist())

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        train_metrics = compute_binary_metrics(train_y_true, train_y_prob)
        val_metrics, _, _ = evaluate_loader(model, val_loader, device, criterion=criterion)
        val_loss = val_metrics.get("loss", 0.0)
        val_auc = val_metrics["auc_roc"] or 0.0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": train_metrics["acc_overall"],
                "val_acc": val_metrics["acc_overall"],
                "train_auc": train_metrics["auc_roc"] or 0.0,
                "val_auc": val_auc,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"train_auc={train_metrics['auc_roc']:.4f} val_auc={val_auc:.4f} | "
            f"val_acc={val_metrics['acc_overall']:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({"model_state_dict": model.state_dict(), "config": vars(args)}, ckpt_path)

    train_sec = time.perf_counter() - t_train_start

    # Muat checkpoint terbaik untuk evaluasi test lintas generator
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    cond_label = f"jpeg_q{args.eval_jpeg_quality}" if args.eval_jpeg_quality else None
    test_overall, test_preds, inf_ms = evaluate_loader(model, test_loader, device, condition_override=cond_label)
    test_per_gen = evaluate_per_generator(test_preds)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)

    summary = {
        "run_name": args.run_name,
        "model": args.model,
        "device": str(device),
        "config": vars(args),
        "parameters": param_info,
        "checkpoint_size_mb": ckpt_mb,
        "train_time_sec": round(train_sec, 2),
        "inference_ms_per_image": round(inf_ms, 3),
        "best_val_auc": best_val_auc,
        "history": history,
        "test_overall": test_overall,
        "test_per_generator": test_per_gen,
    }

    res_dir = Path("experiments/results") / args.run_name
    save_metrics_json(summary, res_dir / "metrics.json")
    save_predictions_csv(test_preds, res_dir / "test_predictions.csv")
    print(f"[{args.run_name}] Selesai! Test AUC={test_overall['auc_roc']} | Hasil di {res_dir}")


if __name__ == "__main__":
    main()
