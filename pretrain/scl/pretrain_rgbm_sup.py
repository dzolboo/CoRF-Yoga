import os
import time
import json
import argparse
import datetime
import random
import subprocess
import csv

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_rgbm_sup import ContrastiveMultimodalDataset, unified_collate_fn
from encoders_rgbm_sup import RGBEncoder, MotionEncoder, ProjectionHead
from loss_supcon import SupConLoss

# =============================================================================
# Utils
# =============================================================================
def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def get_git_commit_hash() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.STDOUT
        ).decode("utf-8").strip()
    except Exception:
        commit = "unknown"
    return commit


def save_checkpoint(path: str,
                    epoch: int,
                    best_loss: float,
                    avg_loss: float,
                    enc_rgb: torch.nn.Module,
                    enc_mot: torch.nn.Module,
                    proj_rgb: torch.nn.Module,
                    proj_mot: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    scheduler,
                    scaler,
                    args: argparse.Namespace):
    ckpt = {
        "epoch": epoch,
        "best_loss": float(best_loss),
        "avg_loss": float(avg_loss),
        "args": vars(args),
        "enc_rgb": enc_rgb.state_dict(),
        "enc_mot": enc_mot.state_dict(),
        "proj_rgb": proj_rgb.state_dict(),
        "proj_mot": proj_mot.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(ckpt, path)

# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="CoRF-Yoga RGB-Motion Supervised Contrastive Pretraining"
    )

    # I/O
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--index_csv", type=str, required=True, help="supcon_index.csv (file,label_id,label)")
    parser.add_argument("--out", type=str, default="runs/corfyoga_pretrain_rgbm_supcon")
    parser.add_argument("--save_every", type=int, default=10, help="Save periodic checkpoints every N epochs")

    # Training
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--clip_len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--num_workers", type=int, default=8)

    # Modalities
    parser.add_argument("--use_rgb", action="store_true", help="Use RGB views in SupCon")
    parser.add_argument("--use_motion", action="store_true", help="Use Motion views in SupCon")

    # Separate learning rates
    parser.add_argument("--lr_rgb", type=float, default=4e-4)
    parser.add_argument("--lr_mot", type=float, default=3e-4)
    parser.add_argument("--lr_proj", type=float, default=1e-3)

    # Optimization
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # Scheduler
    parser.add_argument("--scheduler", choices=["none", "cosine", "step"], default="cosine")
    parser.add_argument("--step_size", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.1)
    
    # Projection
    parser.add_argument("--proj_hidden_dim", type=int, default=128)
    parser.add_argument("--proj_out_dim", type=int, default=128)

    args = parser.parse_args()

    # Default: use both modalities if no flag specified
    if not args.use_rgb and not args.use_motion:
        args.use_rgb = True
        args.use_motion = True

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    set_seed(args.seed, deterministic=args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Output dirs
    os.makedirs(args.out, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = os.path.join(args.out, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    log_csv = os.path.join(run_dir, "train_log.csv")
    with open(log_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "avg_loss",
            "zero_pos_batches",
            "lr_rgb",
            "lr_mot",
            "lr_proj",
            "tau",
            "clip_len",
            "proj_hidden_dim",
            "proj_out_dim",
            "batch",
        ])
    
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    enc_root = os.path.join(run_dir, "encoders")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(enc_root, exist_ok=True)

    enc_rgb_dir = os.path.join(enc_root, "rgb")
    enc_mot_dir = os.path.join(enc_root, "motion")
    os.makedirs(enc_rgb_dir, exist_ok=True)
    os.makedirs(enc_mot_dir, exist_ok=True)

    # Save config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(
            {
                "args": vars(args),
                "git_commit": get_git_commit_hash(),
                "device": str(device),
                "timestamp": timestamp,
            },
            f,
            indent=2,
        )

    # AMP scaler (CUDA-safe)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # Dataset / Loader (labels come from index_csv)
    dataset = ContrastiveMultimodalDataset(
        data_dir=args.data,
        img_size=224,
        clip_len=args.clip_len,
        index_csv=args.index_csv,
        strict_labels=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=unified_collate_fn,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Num batches per epoch: {len(loader)}")
    print(f"Using modalities: RGB={args.use_rgb}, Motion={args.use_motion}")
    print(f"clip_len={args.clip_len}, proj_hidden_dim={args.proj_hidden_dim}, proj_out_dim={args.proj_out_dim}")

    # Models
    enc_rgb = RGBEncoder(pretrained=True).to(device)
    enc_mot = MotionEncoder(input_channels=192).to(device)
    proj_rgb = ProjectionHead(512, args.proj_hidden_dim, args.proj_out_dim).to(device)
    proj_mot = ProjectionHead(512, args.proj_hidden_dim, args.proj_out_dim).to(device)

    all_params = (
        list(enc_rgb.parameters())
        + list(enc_mot.parameters())
        + list(proj_rgb.parameters())
        + list(proj_mot.parameters())
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_rgb.parameters(), "lr": args.lr_rgb},
            {"params": enc_mot.parameters(), "lr": args.lr_mot},
            {"params": proj_rgb.parameters(), "lr": args.lr_proj},
            {"params": proj_mot.parameters(), "lr": args.lr_proj},
        ],
        weight_decay=args.weight_decay,
    )

    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.step_size, args.gamma)
    else:
        scheduler = None

    supcon = SupConLoss(temperature=args.tau, normalize=True).to(device)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_loss = float("inf")
    best_epoch = -1
    avg_loss = float("inf")   # (optional safety)
    
    train_start_time = time.time()
    epoch_times = []

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        enc_rgb.train(); enc_mot.train()
        proj_rgb.train(); proj_mot.train()

        total_loss = 0.0
        steps = 0
        zero_pos_batches = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            if "label" not in batch:
                continue

            y = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                views = []

                if args.use_rgb:
                    if "rgb" not in batch:
                        raise RuntimeError("use_rgb=True but batch has no 'rgb'")
                    img_v1, img_v2 = batch["rgb"]
                    img_v1 = img_v1.to(device, non_blocking=True)
                    img_v2 = img_v2.to(device, non_blocking=True)

                    z_rgb1 = F.normalize(proj_rgb(enc_rgb(img_v1)), dim=1)
                    z_rgb2 = F.normalize(proj_rgb(enc_rgb(img_v2)), dim=1)
                    views += [z_rgb1, z_rgb2]

                if args.use_motion:
                    if "motion" not in batch:
                        raise RuntimeError("use_motion=True but batch has no 'motion'")
                    mot_v1, mot_v2 = batch["motion"]
                    mot_v1 = mot_v1.to(device, non_blocking=True)
                    mot_v2 = mot_v2.to(device, non_blocking=True)

                    z_mot1 = F.normalize(proj_mot(enc_mot(mot_v1)), dim=1)
                    z_mot2 = F.normalize(proj_mot(enc_mot(mot_v2)), dim=1)
                    views += [z_mot1, z_mot2]

                if len(views) == 0:
                    raise RuntimeError("No views were added. Use --use_rgb and/or --use_motion.")

                features = torch.stack(views, dim=1)  # (B, V, D)
                loss = supcon(features, y)

            # Frequent zero-positive batches may indicate insufficient batch diversity.
            if loss.item() == 0.0:
                zero_pos_batches += 1

            scaler.scale(loss).backward()

            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            steps += 1

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                V=len(views),
                zero=f"{zero_pos_batches}",
            )

        if scheduler is not None:
            scheduler.step()

        avg_loss = total_loss / max(steps, 1)
        
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        elapsed_time = time.time() - train_start_time
        remaining_epochs = args.epochs - epoch
        est_remaining_time = avg_epoch_time * remaining_epochs

        print(
            f"Epoch {epoch} | "
            f"Loss={avg_loss:.4f} | "
            f"Time={epoch_time/60:.2f} min | "
            f"Avg={avg_epoch_time/60:.2f} min | "
            f"Elapsed={elapsed_time/3600:.2f} hr | "
            f"Remaining={est_remaining_time/3600:.2f} hr"
        )

        # Periodic checkpoint
        if args.save_every > 0 and (epoch % args.save_every == 0):
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_epoch_{epoch:04d}.pth")
            save_checkpoint(
                ckpt_path, epoch, best_loss, avg_loss,
                enc_rgb, enc_mot, proj_rgb, proj_mot,
                optimizer, scheduler, scaler, args
            )

        # Best checkpoint + best weights
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_epoch = epoch

            # Save best encoder and projection weights
            torch.save(enc_rgb.state_dict(), os.path.join(enc_rgb_dir, "encoder_best.pth"))
            torch.save(enc_mot.state_dict(), os.path.join(enc_mot_dir, "encoder_best.pth"))
            torch.save(proj_rgb.state_dict(), os.path.join(enc_rgb_dir, "proj_best.pth"))
            torch.save(proj_mot.state_dict(), os.path.join(enc_mot_dir, "proj_best.pth"))

            # Also save a best training checkpoint (includes optimizer/scheduler/scaler)
            best_ckpt_path = os.path.join(ckpt_dir, "ckpt_best.pth")
            save_checkpoint(
                best_ckpt_path, epoch, best_loss, avg_loss,
                enc_rgb, enc_mot, proj_rgb, proj_mot,
                optimizer, scheduler, scaler, args
            )
            
        current_lrs = [pg["lr"] for pg in optimizer.param_groups]
        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                avg_loss,
                zero_pos_batches,
                current_lrs[0],
                current_lrs[1],
                current_lrs[2],
                args.tau,
                args.clip_len,
                args.proj_hidden_dim,
                args.proj_out_dim,
                args.batch,
            ])

    # Final checkpoint
    final_ckpt_path = os.path.join(ckpt_dir, "ckpt_final.pth")
    save_checkpoint(
        final_ckpt_path, args.epochs, best_loss, avg_loss,
        enc_rgb, enc_mot, proj_rgb, proj_mot,
        optimizer, scheduler, scaler, args
    )

    print(f"SupCon pretraining finished. Outputs saved to {run_dir}")
    
    print(f"Best AvgSupConLoss={best_loss:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
