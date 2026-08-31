import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import random
import time
import datetime
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt

import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from pretrain.self_scl.augments_rgbm import augment_skeleton
from pretrain.self_scl.encoders_rgbm import MotionEncoder

# -----------------------------------------------------------------------------
# Seeding
# -----------------------------------------------------------------------------
def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

def plot_ieee_confusion_matrix(cm, class_names, save_path, mode="combined"):

    display_names = [name.replace('_', ' ') for name in class_names]
    
    # 1. Typography
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["font.weight"] = "bold"
    
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = (cm.astype(float) / row_sums) * 100

    # 2. Figure canvas
    fig, ax = plt.subplots(figsize=(18, 15)) 
  
    sns.heatmap(
        cm_norm,
        annot=False,
        cmap="Greens",
        xticklabels=display_names,
        yticklabels=display_names,
        cbar_kws={'label': 'Classification Accuracy (%)', 'shrink': 0.85},
        linewidths=1.5,
        linecolor='white',
        vmin=0, vmax=100,
        ax=ax
    )

    # 3. Cell annotations
    cell_font_size = 28 

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            perc = cm_norm[i, j]
            
            # Flip text color only on dark green (> 45%)
            text_color = "white" if perc > 60.0 else "black"
            
            if mode == "combined":
                # Integer accuracy (no decimal) makes the text chunkier/sharper
                text_str = f"{count}\n{perc:.1f}%" 
                ax.text(j + 0.5, i + 0.5, text_str, 
                        ha="center", va="center", color=text_color, 
                        fontsize=cell_font_size, fontweight='bold',
                        linespacing=1.3)
            else:
                val = f"{count}" if mode == "raw" else f"{perc:.1f}%"
                ax.text(j + 0.5, i + 0.5, val, 
                        ha="center", va="center", color=text_color, 
                        fontsize=cell_font_size, fontweight='bold')

    # 4. Axis labels
    ax.set_ylabel("True Label", fontsize=34, fontweight="bold", labelpad=25)
    ax.set_xlabel("Predicted Label", fontsize=34, fontweight="bold", labelpad=25)
    
    plt.xticks(rotation=45, ha="right", fontsize=24, fontweight='bold')
    plt.yticks(rotation=0, fontsize=24, fontweight='bold')

    # Colorbar adjustment
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=22)
    cbar.set_label('Classification Accuracy (%)', size=26, weight='bold')

    plt.tight_layout()
    
    # 5. Save figure
    plt.savefig(save_path, dpi=600, bbox_inches="tight")
    print(f"Figure saved to: {save_path}")
    plt.close()

def plot_aggregated_learning_curves(train_losses, val_losses, train_accs, val_accs, save_path):
    """Mean ± std across folds."""
    t_loss = np.array(train_losses)  # (F, E)
    v_loss = np.array(val_losses)
    t_acc = np.array(train_accs)
    v_acc = np.array(val_accs)

    mean_t_loss, std_t_loss = np.mean(t_loss, axis=0), np.std(t_loss, axis=0)
    mean_v_loss, std_v_loss = np.mean(v_loss, axis=0), np.std(v_loss, axis=0)
    mean_t_acc,  std_t_acc  = np.mean(t_acc, axis=0),  np.std(t_acc, axis=0)
    mean_v_acc,  std_v_acc  = np.mean(v_acc, axis=0),  np.std(v_acc, axis=0)

    epochs_range = range(1, len(mean_t_loss) + 1)

    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, mean_t_loss, label="Train Loss")
    plt.fill_between(epochs_range, mean_t_loss - std_t_loss, mean_t_loss + std_t_loss, alpha=0.1)
    plt.plot(epochs_range, mean_v_loss, label="Val Loss")
    plt.fill_between(epochs_range, mean_v_loss - std_v_loss, mean_v_loss + std_v_loss, alpha=0.1)
    plt.title("Aggregated Loss (Mean ± Std)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, mean_t_acc, label="Train Acc")
    plt.fill_between(epochs_range, mean_t_acc - std_t_acc, mean_t_acc + std_t_acc, alpha=0.1)
    plt.plot(epochs_range, mean_v_acc, label="Val Acc")
    plt.fill_between(epochs_range, mean_v_acc - std_v_acc, mean_v_acc + std_v_acc, alpha=0.1)
    plt.title("Aggregated Accuracy (Mean ± Std)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# -----------------------------------------------------------------------------
# Dataset: labeled motion -> Self-SCL input (192, T) using augment_skeleton
# -----------------------------------------------------------------------------
class LabeledMotionSelfSCLInputDataset(Dataset):
    """
    Produces motion inputs compatible with the pretrained Self-SCL motion encoder.

    Output shape:
        x: (192, T)

    Processing:
        scale -> root-centering -> velocity computation -> pad/crop -> noise
    """
    def __init__(
        self,
        df_split: pd.DataFrame,
        data_dir: str,
        clip_len: int = 16,
        num_joints: int = 32,
        motion_unit_scale: float = 100.0,
        is_train: bool = True,
        strict: bool = True,
        noise_std_train: float = 0.005,
    ):
        self.df = df_split.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.clip_len = int(clip_len)
        self.num_joints = int(num_joints)
        self.motion_unit_scale = float(motion_unit_scale)
        self.is_train = bool(is_train)
        self.strict = bool(strict)
        self.noise_std_train = float(noise_std_train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip_id = str(row["clip_id"])
        label_id = int(row["class_id"])
        path = self.data_dir / f"{clip_id}.npz"

        if self.strict and (not path.exists()):
            raise FileNotFoundError(f"Missing clip file: {path}")

        try:
            with np.load(path) as data:
                mot = data["motion"].astype(np.float32)  # (T,J,3) in cm

            mot = torch.from_numpy(mot).float()

            x = augment_skeleton(
                mot,
                clip_len=self.clip_len,
                num_joints=self.num_joints,
                motion_unit_scale=self.motion_unit_scale,
                train=self.is_train,
                noise_std=(self.noise_std_train if self.is_train else 0.0),
            )  # (192, T)

            y = torch.tensor(label_id, dtype=torch.long)
            return x, y

        except Exception as e:
            if self.strict:
                raise RuntimeError(f"Failed loading {path}: {e}")
            dummy_x = torch.zeros(self.num_joints * 6, self.clip_len, dtype=torch.float32)
            dummy_y = torch.tensor(0, dtype=torch.long)
            return dummy_x, dummy_y


# -----------------------------------------------------------------------------
# Model: Frozen Self-SCL motion encoder + classifier head
# -----------------------------------------------------------------------------
class FrozenSelfSCLMotionClassifier(nn.Module):
    def __init__(self, enc_mot: MotionEncoder, num_classes: int, feat_dim: int = 512):
        super().__init__()
        self.enc = enc_mot
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: (B, 192, T)
        h = self.enc(x)       # (B, 512)
        return self.head(h)   # (B, num_classes)

# -----------------------------------------------------------------------------
# Encoder loader (.pth file or checkpoint containing a state_dict)
# -----------------------------------------------------------------------------
def resolve_encoder_file(encoder_path: str) -> str:
    """
    Accepts either:
      - a direct .pth file path
      - a directory containing encoder_best.pth / encoder_epoch*.pth / *.pth
    Returns a single .pth file path.
    """
    p = Path(encoder_path)
    if p.is_file():
        return str(p)

    if not p.exists():
        raise FileNotFoundError(f"encoder_path does not exist: {encoder_path}")

    if p.is_dir():
        # Prefer common names
        preferred = ["encoder_best.pth", "motion_encoder.pth", "encoder.pth"]
        for name in preferred:
            cand = p / name
            if cand.exists():
                return str(cand)

        # Else pick newest .pth
        all_pth = sorted(p.glob("*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
        if not all_pth:
            raise FileNotFoundError(f"No .pth files found in encoder directory: {encoder_path}")
        return str(all_pth[0])

    raise ValueError(f"Invalid encoder_path: {encoder_path}")


def load_frozen_motion_encoder(encoder_path: str, device: torch.device) -> MotionEncoder:
    enc_file = resolve_encoder_file(encoder_path)
    print(f"Loading frozen Self-SCL motion encoder from:\n  {enc_file}")

    state = torch.load(enc_file, map_location=device)

    enc = MotionEncoder(input_channels=192).to(device)

    # Load encoder weights from either a raw state_dict or checkpoint dictionary
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        enc.load_state_dict(state["state_dict"], strict=True)
    else:
        enc.load_state_dict(state, strict=True)

    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False

    return enc

def measure_end_to_end_inference_motion(model, data_loader, device, max_batches=None, warmup_batches=1):
    """
    Measures end-to-end inference latency on motion data:
      - npz loading
      - motion preprocessing via augment_skeleton
      - host->device transfer
      - model forward

    Returns:
        avg_batch_ms, avg_sample_ms, num_batches_measured, num_samples_measured
    """
    model.eval()

    batch_times_ms = []
    num_samples_total = 0
    measured_batches = 0

    data_iter = iter(data_loader)

    with torch.no_grad():
        batch_idx = 0
        while True:
            if max_batches is not None and measured_batches >= max_batches:
                break

            try:
                start = time.perf_counter()
                x, y = next(data_iter)   # includes dataset loading + preprocessing
                x = x.to(device, non_blocking=True)
                _ = model(x)

                if device.type == "cuda":
                    torch.cuda.synchronize()

                end = time.perf_counter()

            except StopIteration:
                break

            elapsed_ms = (end - start) * 1000.0

            if batch_idx >= warmup_batches:
                batch_times_ms.append(elapsed_ms)
                num_samples_total += x.size(0)
                measured_batches += 1

            batch_idx += 1

    if measured_batches == 0 or num_samples_total == 0:
        return 0.0, 0.0, 0, 0

    avg_batch_ms = float(np.mean(batch_times_ms))
    avg_sample_ms = float(np.sum(batch_times_ms) / num_samples_total)

    return avg_batch_ms, avg_sample_ms, measured_batches, num_samples_total

# -----------------------------------------------------------------------------
# Main train/eval loop
# -----------------------------------------------------------------------------
def train_and_eval(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    print(f"Protocol: LOSO by '{args.subject_col}' + subject-wise val split")
    print(f"Encoder path: {args.encoder_path}")

    # 1) Load & filter manifest (remove Transition)
    df_index = pd.read_csv(args.manifest)
    df_index = df_index[df_index["label"] != "Transition"].copy()
    df_index = df_index[df_index["label"].notna() & (df_index["label"].astype(str).str.len() > 0)].copy()
    df_index.reset_index(drop=True, inplace=True)

    # 2) label -> class_id
    unique_labels = sorted(df_index["label"].unique())
    label_to_id = {name: i for i, name in enumerate(unique_labels)}
    id_to_label = {i: name for i, name in enumerate(unique_labels)}
    df_index["class_id"] = df_index["label"].map(label_to_id).astype(int)
    num_classes = len(unique_labels)
    
    if args.subject_col not in df_index.columns:
        raise ValueError(
            f"Subject column '{args.subject_col}' not found in manifest. "
            f"Available columns: {list(df_index.columns)}"
        )

    subjects = sorted(df_index[args.subject_col].astype(str).unique())

    print(f"Classes: {num_classes} | Samples: {len(df_index)}")
    print(f"Subjects ({len(subjects)}): {subjects}")

    # 3) output folders
    exp_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_root = Path(args.out_dir) / exp_ts
    experiment_root.mkdir(parents=True, exist_ok=True)
    print(f"\n Global Experiment Folder: {experiment_root}")

    fractions = [f for f in args.fractions if 0 < f <= 1.0]

    for fraction in fractions:
        print(f"\n{'='*70}")
        print(f"FRACTION = {fraction:.2f} ({int(fraction*100)}% of LOSO-TRAIN)")
        print(f"{'='*70}")

        results_dir = experiment_root / f"fraction_{fraction:.2f}"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        test_fold_accs, test_fold_losses = [], []
        test_fold_macro_f1s = []
        all_test_preds, all_test_labels = [], []
        fold_train_times, fold_peak_mem_gb = [], []
        per_subject_rows = []

        all_fold_train_losses, all_fold_val_losses = [], []
        all_fold_train_accs, all_fold_val_accs = [], []

        last_model = None
        
        for fold_id, test_subject in enumerate(subjects):
            print(f"\n--- LOSO FOLD {fold_id+1}/{len(subjects)} | TEST SUBJECT = {test_subject} ---")

            df_test = df_index[df_index[args.subject_col].astype(str) == str(test_subject)].copy()
            df_train_full = df_index[df_index[args.subject_col].astype(str) != str(test_subject)].copy()

            print(f" Train subjects: {df_train_full[args.subject_col].nunique()} | Test subject: {test_subject}")
            print(f" Train samples: {len(df_train_full)} | Test samples: {len(df_test)}")

            # Subject-wise train/val split
            remaining_subjects = sorted(df_train_full[args.subject_col].astype(str).unique())

            if len(remaining_subjects) <= args.val_subjects:
                print(
                    f"Fold {fold_id+1}: not enough remaining subjects for subject-wise val split. "
                    f"Remaining={len(remaining_subjects)}, val_subjects={args.val_subjects}"
                )
                continue

            rng = np.random.RandomState(args.seed + fold_id)
            val_subjects = sorted(
                rng.choice(remaining_subjects, size=args.val_subjects, replace=False).tolist()
            )
            train_subjects = sorted([s for s in remaining_subjects if s not in val_subjects])

            df_train = df_train_full[df_train_full[args.subject_col].astype(str).isin(train_subjects)].copy()
            df_val = df_train_full[df_train_full[args.subject_col].astype(str).isin(val_subjects)].copy()
            
            # Apply fraction ONLY on training subjects
            if fraction < 1.0:
                keep_indices = []
                for class_id, group in df_train.groupby("class_id"):
                    k = max(1, int(len(group) * fraction))
                    keep_indices.extend(rng.choice(group.index.to_numpy(), size=k, replace=False))
                df_train = df_train.loc[keep_indices].reset_index(drop=True)
                df_train = df_train.sample(frac=1.0, random_state=args.seed + fold_id).reset_index(drop=True)
                
            if len(df_train) == 0 or len(df_val) == 0:
                print(f" Fold {fold_id+1}: empty train or val split after subject-wise split.")
                continue
            
            print(f"   Train unique subjects: {train_subjects}")
            print(f"   Val unique subjects: {val_subjects}")
            print(f"   Final split -> Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
            
            if len(df_train) < args.batch:
                print(f"Skip fold: train set ({len(df_train)}) smaller than batch ({args.batch})")
                continue

            # Loaders (avoid BatchNorm(1) edge case)
            remainder = len(df_train) % args.batch
            use_drop_last = (len(df_train) >= args.batch) and (remainder == 1)

            train_loader = DataLoader(
                LabeledMotionSelfSCLInputDataset(
                    df_train, args.data_dir,
                    clip_len=args.clip_len,
                    num_joints=args.num_joints,
                    motion_unit_scale=args.motion_unit_scale,
                    is_train=True,
                    strict=args.strict_loading,
                ),
                batch_size=args.batch,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=use_drop_last,
            )

            val_loader = DataLoader(
                LabeledMotionSelfSCLInputDataset(
                    df_val, args.data_dir,
                    clip_len=args.clip_len,
                    num_joints=args.num_joints,
                    motion_unit_scale=args.motion_unit_scale,
                    is_train=False,
                    strict=args.strict_loading,
                ),
                batch_size=args.batch,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )

            test_loader = DataLoader(
                LabeledMotionSelfSCLInputDataset(
                    df_test, args.data_dir,
                    clip_len=args.clip_len,
                    num_joints=args.num_joints,
                    motion_unit_scale=args.motion_unit_scale,
                    is_train=False,
                    strict=args.strict_loading,
                ),
                batch_size=args.batch,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )
            
            timing_test_loader = DataLoader(
                LabeledMotionSelfSCLInputDataset(
                    df_test, args.data_dir,
                    clip_len=args.clip_len,
                    num_joints=args.num_joints,
                    motion_unit_scale=args.motion_unit_scale,
                    is_train=False,
                    strict=args.strict_loading,
                ),
                batch_size=args.batch,
                shuffle=False,
                num_workers=0,   # important: honest loading/preprocessing timing
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )

            # Build frozen encoder + head
            enc_frozen = load_frozen_motion_encoder(args.encoder_path, device=device)
            model = FrozenSelfSCLMotionClassifier(enc_frozen, num_classes=num_classes, feat_dim=512).to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=0.01)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

            fold_train_losses, fold_val_losses = [], []
            fold_train_accs, fold_val_accs = [], []

            start_time = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            # Train epochs
            for epoch in range(args.epochs):
                model.train()
                run_loss = 0.0
                correct = 0
                total = 0

                for x, y in tqdm(train_loader, desc=f"LOSO {fold_id+1}/{len(subjects)} Ep {epoch+1}/{args.epochs}", leave=False):
                    x = x.to(device, non_blocking=True)  # (B,192,T)
                    y = y.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()

                    bs = y.size(0)
                    run_loss += loss.item() * bs
                    pred = logits.argmax(dim=1)
                    total += bs
                    correct += (pred == y).sum().item()

                t_loss = run_loss / max(1, total)
                t_acc = correct / max(1, total)

                model.eval()
                v_loss_sum = 0.0
                v_correct = 0
                v_total = 0
                with torch.no_grad():
                    for x, y in val_loader:
                        x = x.to(device, non_blocking=True)
                        y = y.to(device, non_blocking=True)
                        logits = model(x)
                        loss = criterion(logits, y)

                        bs = y.size(0)
                        v_loss_sum += loss.item() * bs
                        pred = logits.argmax(dim=1)
                        v_total += bs
                        v_correct += (pred == y).sum().item()

                v_loss = v_loss_sum / max(1, v_total)
                v_acc = v_correct / max(1, v_total)

                fold_train_losses.append(t_loss)
                fold_val_losses.append(v_loss)
                fold_train_accs.append(t_acc)
                fold_val_accs.append(v_acc)

                print(
                    f"   Ep {epoch+1:02d} | Train Loss {t_loss:.4f} Acc {t_acc:.4f} | "
                    f"Val Loss {v_loss:.4f} Acc {v_acc:.4f}"
                )

                scheduler.step()

            fold_train_times.append(time.time() - start_time)
            if torch.cuda.is_available():
                fold_peak_mem_gb.append(torch.cuda.max_memory_allocated() / (1024 ** 3))
            else:
                fold_peak_mem_gb.append(0.0)

            all_fold_train_losses.append(fold_train_losses)
            all_fold_val_losses.append(fold_val_losses)
            all_fold_train_accs.append(fold_train_accs)
            all_fold_val_accs.append(fold_val_accs)

            # TEST
            model.eval()
            test_preds, test_labels = [], []
            test_loss_sum = 0.0
            test_total = 0

            with torch.no_grad():
                for x, y in test_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits = model(x)
                    loss = criterion(logits, y)

                    bs = y.size(0)
                    test_loss_sum += loss.item() * bs
                    test_total += bs

                    pred = logits.argmax(dim=1)
                    test_preds.extend(pred.cpu().numpy().tolist())
                    test_labels.extend(y.cpu().numpy().tolist())
            
            fold_test_loss = test_loss_sum / max(1, test_total)
            fold_test_acc = accuracy_score(test_labels, test_preds)
            fold_macro_f1 = f1_score(test_labels, test_preds, average="macro", zero_division=0)
            test_fold_macro_f1s.append(fold_macro_f1)
            
            e2e_batch_ms, e2e_sample_ms, e2e_num_batches, e2e_num_samples = measure_end_to_end_inference_motion(
                model=model,
                data_loader=timing_test_loader,
                device=device,
                max_batches=None,
                warmup_batches=0,
            )

            test_fold_losses.append(fold_test_loss)
            test_fold_accs.append(fold_test_acc)
            all_test_preds.extend(test_preds)
            all_test_labels.extend(test_labels)
                     
            per_subject_rows.append({
                "test_subject": test_subject,
                "val_subjects": ",".join(val_subjects),
                "test_loss": fold_test_loss,
                "test_accuracy": fold_test_acc,
                "fold_macro_f1": fold_macro_f1,
                "n_test_samples": len(df_test),
                "fraction": float(fraction),
                "n_train_samples": len(df_train),
                "n_val_samples": len(df_val),
                "e2e_batch_ms": e2e_batch_ms,
                "e2e_sample_ms": e2e_sample_ms,
                "e2e_num_batches": e2e_num_batches,
                "e2e_num_samples": e2e_num_samples,
            })

            print(f" TEST SUBJECT {test_subject} | Loss {fold_test_loss:.4f} | Acc {fold_test_acc:.4f}")
            print(
                f" MOTION E2E TIMING | "
                f"{e2e_batch_ms:.2f} ms/batch | {e2e_sample_ms:.2f} ms/sample"
            )

            # Save per-fold checkpoint (encoder frozen + head)
            fold_model_path = results_dir / f"motion_self_scl_frozen_subject_{test_subject}.pth"
            torch.save(
                {
                        "encoder_file": resolve_encoder_file(args.encoder_path),
                        "head_state": model.head.state_dict(),
                        "num_classes": num_classes,
                        "labels": unique_labels,
                        "fold_id": fold_id,
                        "fraction": float(fraction),
                        "test_subject": test_subject,
                        "subject_col": args.subject_col,
                        "val_subjects": val_subjects,
                    },
                    fold_model_path,
                )

            last_model = model
        
        if len(all_fold_train_losses) > 0:
            plot_aggregated_learning_curves(
                all_fold_train_losses, all_fold_val_losses,
                all_fold_train_accs, all_fold_val_accs,
                results_dir / "Learning_Curve.png"
            )

        if len(all_test_labels) == 0:
            print(f" No successful LOSO folds for fraction {fraction:.2f}. Skipping aggregation.")
            continue

        # Hardware stats (use last_model)
        dummy_in = torch.randn(1, args.num_joints * 6, args.clip_len).to(device)  # (1,192,T)

        t0 = time.time()
        with torch.no_grad():
            for _ in range(100):
                _ = last_model(dummy_in)
        inference_ms = ((time.time() - t0) / 100.0) * 1000.0

        params_m = sum(p.numel() for p in last_model.parameters()) / 1e6

        peak_mem_gb = float(np.max(fold_peak_mem_gb)) if fold_peak_mem_gb else 0.0
        gpu_util_pct = 0.0
        if torch.cuda.is_available():
            total_mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            if total_mem_gb > 0:
                gpu_util_pct = (peak_mem_gb / total_mem_gb) * 100.0

        class_names = [id_to_label[i] for i in range(num_classes)]
        report_dict = classification_report(
            all_test_labels, all_test_preds,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )
        macro_f1 = report_dict["macro avg"]["f1-score"]
      
        mean_e2e_batch_ms = float(np.mean([r["e2e_batch_ms"] for r in per_subject_rows])) if len(per_subject_rows) else 0.0
        std_e2e_batch_ms = float(np.std([r["e2e_batch_ms"] for r in per_subject_rows])) if len(per_subject_rows) else 0.0
        mean_e2e_sample_ms = float(np.mean([r["e2e_sample_ms"] for r in per_subject_rows])) if len(per_subject_rows) else 0.0
        std_e2e_sample_ms = float(np.std([r["e2e_sample_ms"] for r in per_subject_rows])) if len(per_subject_rows) else 0.0
        
        summary = {
            "fraction": float(fraction),
            "eval_protocol": "LOSO",
            "subject_col": args.subject_col,
            "num_subjects": len(subjects),
            "mean_test_accuracy": float(np.mean(test_fold_accs)) if len(test_fold_accs) else 0.0,
            "std_test_accuracy": float(np.std(test_fold_accs)) if len(test_fold_accs) else 0.0,
            "mean_macro_f1_across_folds": float(np.mean(test_fold_macro_f1s)) if len(test_fold_macro_f1s) else 0.0,
            "std_macro_f1_across_folds": float(np.std(test_fold_macro_f1s)) if len(test_fold_macro_f1s) else 0.0,
            "pooled_macro_f1_test": float(macro_f1),
            "avg_train_time_hr": float(np.mean(fold_train_times) / 3600.0) if len(fold_train_times) else 0.0,
            "inference_latency_ms": float(inference_ms),   # model-only timing
            "params_M": float(params_m),
            "peak_memory_gb": float(peak_mem_gb),
            "gpu_util_pct": float(gpu_util_pct),
            "e2e_batch_ms_mean": mean_e2e_batch_ms,
            "e2e_batch_ms_std": std_e2e_batch_ms,
            "e2e_sample_ms_mean": mean_e2e_sample_ms,
            "e2e_sample_ms_std": std_e2e_sample_ms,
        }
        
        pd.DataFrame([summary]).to_csv(results_dir / "experiment_metrics.csv", index=False)
        pd.DataFrame(report_dict).transpose().to_csv(results_dir / "classification_report.csv")
        pd.DataFrame(per_subject_rows).to_csv(results_dir / "per_subject_results.csv", index=False) 

        cm = confusion_matrix(all_test_labels, all_test_preds)
        plot_ieee_confusion_matrix(cm, class_names, results_dir / "CM_3_Combined.png", mode="combined")

        print(f"\n Fraction {fraction:.2f} done. Saved to: {results_dir}")

    print("\nAll Motion Self-SCL frozen LOSO downstream experiments completed.")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def build_args():
    p = argparse.ArgumentParser("Downstream Motion (Frozen Self-SCL) — LOSO")

    p.add_argument("--data_dir", type=str, required=True, help="Path to training-ready NPZ dataset directory")
    p.add_argument("--manifest", type=str, required=True, help="Path to dataset manifest CSV")
    p.add_argument(
        "--encoder_path",
        type=str,
        required=True,
        help=(
            "Path to motion encoder .pth OR a directory containing it.\n"
        ),
    )
    p.add_argument("--out_dir", type=str, required=True, help="Base output dir (experiment timestamp subfolder will be created)")

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--subject_col", type=str, default="session_id")
    p.add_argument("--val_subjects", type=int, default=1)
    p.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[0.10, 0.25, 0.50, 0.75, 1.0],
        help="Label fractions on LOSO-train set (e.g., 0.5 1.0)",
    )

    p.add_argument("--clip_len", type=int, default=16)
    p.add_argument("--num_joints", type=int, default=32)
    p.add_argument("--motion_unit_scale", type=float, default=100.0)

    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--strict_loading", action="store_true")

    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = build_args()
    train_and_eval(args)
