import os
import json
import argparse
import datetime
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_rgbm import ContrastiveMultimodalDataset, unified_collate_fn
from encoders_rgbm import RGBEncoder, MotionEncoder, ProjectionHead

def offdiag_mean_cosine(z: torch.Tensor) -> torch.Tensor:
    sim = z @ z.T
    b = sim.size(0)
    mask = ~torch.eye(b, dtype=torch.bool, device=z.device)
    return sim[mask].mean()

def mean_feature_std(z: torch.Tensor) -> torch.Tensor:
    return z.std(dim=0).mean()

def grad_norm(module: torch.nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().pow(2).sum().item()
    return total ** 0.5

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


# =============================================================================
# Contrastive Loss (InfoNCE)
# =============================================================================
def contrastive_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    b = z_a.shape[0]
    labels = torch.arange(b, device=z_a.device)
    logits = torch.matmul(z_a, z_b.T) / temperature
    loss_a_to_b = F.cross_entropy(logits, labels)
    loss_b_to_a = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_a_to_b + loss_b_to_a)


def get_lambda(epoch: int, warmup1: int, warmup2: int,
               lam1: float, lam2: float, lam3: float) -> float:
    if epoch <= warmup1:
        return lam1
    elif epoch <= warmup2:
        return lam2
    else:
        return lam3


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="CoRF-Yoga RGB-Motion Self-Supervised Contrastive Pretraining"
    )

    # I/O
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out", type=str, default="runs/corfyoga_pretrain_rgbm")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--manifest", type=str, default=None, help="Optional CSV listing clips to use for pretraining")

    # Training
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--accum_steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--num_workers", type=int, default=8)

    # Separate learning rates
    parser.add_argument("--lr_rgb", type=float, default=4e-4)
    parser.add_argument("--lr_mot", type=float, default=3e-4)
    parser.add_argument("--lr_proj", type=float, default=1e-3)

    # Lambda schedule
    parser.add_argument("--lam_warmup1", type=int, default=5)
    parser.add_argument("--lam_warmup2", type=int, default=10)
    parser.add_argument("--lam1", type=float, default=0.1)
    parser.add_argument("--lam2", type=float, default=0.5)
    parser.add_argument("--lam3", type=float, default=1.0)

    # Loss weights
    parser.add_argument("--w_cross", type=float, default=1.0)
    parser.add_argument("--w_self_rgb", type=float, default=0.5)
    parser.add_argument("--w_self_mot", type=float, default=1.0)

    # Optimization
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # Scheduler
    parser.add_argument("--scheduler", choices=["none", "cosine", "step"], default="cosine")
    parser.add_argument("--step_size", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.1)
    
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--min_lr_scale", type=float, default=1e-3)

    args = parser.parse_args()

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

    # Dataset / Loader
    dataset = ContrastiveMultimodalDataset(
        data_dir=args.data,
        index_csv=args.manifest,
        exclude_transition=True,
        img_size=224,
        clip_len=16,
        crop_scale=(0.2, 1.0),
        jitter_p=0.8,
        jitter_strength=0.8,
        hue_strength=0.2,
    )
    
    print(f"Total clips: {len(dataset)}")
    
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

    # Models
    enc_rgb = RGBEncoder(pretrained=True).to(device)
    enc_mot = MotionEncoder(input_channels=192, use_dropout=False).to(device)
    proj_rgb = ProjectionHead(512, 256, 128).to(device)
    proj_mot = ProjectionHead(512, 256, 128).to(device)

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
        def lr_lambda(current_epoch):
            if current_epoch < args.warmup_epochs:
                return float(current_epoch + 1) / float(max(1, args.warmup_epochs))
            progress = (current_epoch - args.warmup_epochs) / float(
                max(1, args.epochs - args.warmup_epochs)
            )
            cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
            return max(args.min_lr_scale, cosine)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.step_size, args.gamma)
    else:
        scheduler = None

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_loss = float("inf")

    train_start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        enc_rgb.train(); enc_mot.train()
        proj_rgb.train(); proj_mot.train()

        lam = get_lambda(
            epoch,
            args.lam_warmup1,
            args.lam_warmup2,
            args.lam1,
            args.lam2,
            args.lam3,
        )

        total_loss = 0.0
        steps = 0
        
        rgb_std_sum = 0.0
        mot_std_sum = 0.0
        rgb_cos_sum = 0.0
        mot_cos_sum = 0.0
        rgb_norm_sum = 0.0
        mot_norm_sum = 0.0
        grad_rgb_sum = 0.0
        grad_mot_sum = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        for batch in pbar:
            if "rgb" not in batch or "motion" not in batch:
                continue

            img_v1, img_v2 = batch["rgb"]
            mot_v1, mot_v2 = batch["motion"]

            img_v1 = img_v1.to(device, non_blocking=True)
            img_v2 = img_v2.to(device, non_blocking=True)
            mot_v1 = mot_v1.to(device, non_blocking=True)
            mot_v2 = mot_v2.to(device, non_blocking=True)

            if steps % args.accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                h_rgb1 = enc_rgb(img_v1)
                h_rgb2 = enc_rgb(img_v2)
                h_mot1 = enc_mot(mot_v1)
                h_mot2 = enc_mot(mot_v2)
                
                z_rgb1 = F.normalize(proj_rgb(h_rgb1), dim=1)
                z_rgb2 = F.normalize(proj_rgb(h_rgb2), dim=1)
                z_mot1 = F.normalize(proj_mot(h_mot1), dim=1)
                z_mot2 = F.normalize(proj_mot(h_mot2), dim=1)

                loss_cross = 0.5 * (
                    contrastive_loss(z_rgb1, z_mot1, args.tau)
                    + contrastive_loss(z_rgb2, z_mot2, args.tau)
                )

                loss_self_rgb = contrastive_loss(z_rgb1, z_rgb2, args.tau)
                loss_self_mot = contrastive_loss(z_mot1, z_mot2, args.tau)

                loss = (
                    args.w_cross * loss_cross
                    + lam * (args.w_self_rgb * loss_self_rgb + args.w_self_mot * loss_self_mot)
                )
           
            loss_for_log = loss.detach()
            loss = loss / args.accum_steps
            scaler.scale(loss).backward()

            with torch.no_grad():
                rgb_std = 0.5 * (mean_feature_std(h_rgb1) + mean_feature_std(h_rgb2))
                mot_std = 0.5 * (mean_feature_std(h_mot1) + mean_feature_std(h_mot2))
                
                rgb_cos = 0.5 * (offdiag_mean_cosine(z_rgb1) + offdiag_mean_cosine(z_rgb2))
                mot_cos = 0.5 * (offdiag_mean_cosine(z_mot1) + offdiag_mean_cosine(z_mot2))

                rgb_norm = 0.5 * (h_rgb1.norm(dim=1).mean() + h_rgb2.norm(dim=1).mean())
                mot_norm = 0.5 * (h_mot1.norm(dim=1).mean() + h_mot2.norm(dim=1).mean())

            rgb_std_sum += rgb_std.item()
            mot_std_sum += mot_std.item()
            rgb_cos_sum += rgb_cos.item()
            mot_cos_sum += mot_cos.item()
            rgb_norm_sum += rgb_norm.item()
            mot_norm_sum += mot_norm.item()

            if (steps + 1) % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
           
                with torch.no_grad():
                    grad_rgb = grad_norm(enc_rgb)
                    grad_mot = grad_norm(enc_mot)
                grad_rgb_sum += grad_rgb
                grad_mot_sum += grad_mot
                scaler.step(optimizer)
                scaler.update()
            
            total_loss += loss_for_log.item()
            steps += 1

            pbar.set_postfix(
                loss=f"{loss_for_log.item():.4f}",
                cross=f"{loss_cross.item():.3f}",
                rgb=f"{loss_self_rgb.item():.3f}",
                mot=f"{loss_self_mot.item():.3f}",
                lam=f"{lam:.2f}",
                rstd=f"{rgb_std.item():.3f}",
                mstd=f"{mot_std.item():.3f}",
                rcos=f"{rgb_cos.item():.3f}",
                mcos=f"{mot_cos.item():.3f}",
            )

        if scheduler is not None:
            scheduler.step()
        
        avg_loss = total_loss / max(steps, 1)

        avg_rgb_std = rgb_std_sum / max(steps, 1)
        avg_mot_std = mot_std_sum / max(steps, 1)
        avg_rgb_cos = rgb_cos_sum / max(steps, 1)
        avg_mot_cos = mot_cos_sum / max(steps, 1)
        avg_rgb_norm = rgb_norm_sum / max(steps, 1)
        avg_mot_norm = mot_norm_sum / max(steps, 1)
        avg_grad_rgb = grad_rgb_sum / max(steps, 1)
        avg_grad_mot = grad_mot_sum / max(steps, 1)

        print(
            f"Epoch {epoch} | "
            f"AvgLoss={avg_loss:.4f} | "
            f"RGBstd={avg_rgb_std:.4f} Motstd={avg_mot_std:.4f} | "
            f"RGBcos={avg_rgb_cos:.4f} Motcos={avg_mot_cos:.4f} | "
            f"RGBnorm={avg_rgb_norm:.4f} Motnorm={avg_mot_norm:.4f} | "
            f"GradRGB={avg_grad_rgb:.4f} GradMot={avg_grad_mot:.4f}"
        )
        
        if epoch >= 2:
            elapsed = time.time() - train_start_time
            avg_epoch_time = elapsed / epoch
            remaining_epochs = args.epochs - epoch
            eta_seconds = avg_epoch_time * remaining_epochs
            total_estimated = avg_epoch_time * args.epochs

            eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))
            elapsed_str = str(datetime.timedelta(seconds=int(elapsed)))
            avg_epoch_str = str(datetime.timedelta(seconds=int(avg_epoch_time)))
            total_str = str(datetime.timedelta(seconds=int(total_estimated)))

            print(f"Elapsed: {elapsed_str} | Avg/epoch: {avg_epoch_str} | ETA: {eta_str} | Total est: {total_str}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            
            torch.save(enc_rgb.state_dict(), os.path.join(enc_rgb_dir, "encoder_best.pth"))
            torch.save(enc_mot.state_dict(), os.path.join(enc_mot_dir, "encoder_best.pth"))

            torch.save(proj_rgb.state_dict(), os.path.join(enc_rgb_dir, "proj_best.pth"))
            torch.save(proj_mot.state_dict(), os.path.join(enc_mot_dir, "proj_best.pth"))


    print(f"Pretraining finished. Outputs saved to {run_dir}")


if __name__ == "__main__":
    main()
