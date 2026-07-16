import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nibabel as nib
from pathlib import Path
import random
import time
import json
import sys
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import rotate, gaussian_filter, map_coordinates

from model import UNet2D

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROCESSED_DIR = Path("data") / "processed"
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("TMJ SEGMENTATION TRAINING (ATTENTION U-NET)")
print("=" * 60)
print(f"PyTorch: {torch.__version__}")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    print(f"  GPU: {gpu_name}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  CUDA: {torch.version.cuda}")
else:
    raise RuntimeError("CUDA not available! Cannot train on CPU.")
print(f"Seed: {SEED}")
print()


def elastic_deform(image, mask, alpha=12, sigma=4):
    shape = image.shape
    dy = gaussian_filter(np.random.uniform(-1, 1, size=shape), sigma) * alpha
    dx = gaussian_filter(np.random.uniform(-1, 1, size=shape), sigma) * alpha
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    y_coords = np.clip(y + dy, 0, shape[0] - 1)
    x_coords = np.clip(x + dx, 0, shape[1] - 1)
    coords = np.stack([y_coords, x_coords], axis=0)
    img = map_coordinates(image, coords, order=1, mode="reflect").astype(np.float32)
    msk = map_coordinates(mask, coords, order=0, mode="reflect").astype(np.uint8)
    return img, msk


class TMJSliceDataset(Dataset):
    def __init__(self, ct_paths, mask_paths, augment=False):
        self.ct_paths = ct_paths
        self.mask_paths = mask_paths
        self.augment = augment
        self.slices = []
        self._load_slices()

    def _load_slices(self):
        for ct_path, mask_path in zip(self.ct_paths, self.mask_paths):
            ct_nii = nib.load(str(ct_path))
            mask_nii = nib.load(str(mask_path))
            ct_data = ct_nii.get_fdata().astype(np.float32)
            mask_data = mask_nii.get_fdata().astype(np.uint8)
            D = ct_data.shape[-1]
            ct_min, ct_max = ct_data.min(), ct_data.max()
            if ct_max > ct_min:
                ct_data = (ct_data - ct_min) / (ct_max - ct_min)
            for z in range(D):
                self.slices.append((ct_data[:, :, z], mask_data[:, :, z]))
        print(f"  Dataset: {len(self.slices)} slices from {len(self.ct_paths)} volumes")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        ct_slice, mask_slice = self.slices[idx]
        ct_slice = ct_slice.copy()
        mask_slice = mask_slice.copy()
        ct_slice = np.nan_to_num(ct_slice, nan=0.0, posinf=0.0, neginf=0.0)
        if self.augment:
            ct_slice, mask_slice = self._augment(ct_slice, mask_slice)
        H, W = ct_slice.shape
        if H % 16 != 0 or W % 16 != 0:
            pad_h = ((H + 15) // 16) * 16 - H
            pad_w = ((W + 15) // 16) * 16 - W
            ct_slice = np.pad(ct_slice, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            mask_slice = np.pad(mask_slice, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        ct_tensor = torch.from_numpy(ct_slice).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask_slice).long()
        return ct_tensor, mask_tensor

    def _augment(self, ct, mask):
        if random.random() > 0.5:
            ct = np.fliplr(ct).copy()
            mask = np.fliplr(mask).copy()
            mask = np.where(mask == 1, 3, mask)
            mask = np.where(mask == 2, 1, mask)
            mask = np.where(mask == 3, 2, mask)
        if random.random() > 0.5:
            ct = np.flipud(ct).copy()
            mask = np.flipud(mask).copy()
        angle = random.uniform(-10, 10)
        if abs(angle) > 0.5:
            ct = rotate(ct, angle, axes=(0, 1), reshape=False, order=1, mode="nearest")
            mask = rotate(mask, angle, axes=(0, 1), reshape=False, order=0, mode="nearest")
        if random.random() > 0.85 and np.any(mask > 0):
            ct, mask = elastic_deform(ct, mask, alpha=12, sigma=4)
        if random.random() > 0.5:
            gamma = random.uniform(0.7, 1.3)
            ct = np.power(ct, gamma)
        if random.random() > 0.5:
            ct = ct + random.uniform(-0.05, 0.05)
            ct = np.clip(ct, 0, 1)
        if random.random() > 0.5:
            ct = ct + np.random.uniform(-0.02, 0.02, size=ct.shape).astype(np.float32)
            ct = np.clip(ct, 0, 1)
        return ct, mask


def compute_class_weights(mask_paths, n_classes=3):
    counts = np.zeros(n_classes, dtype=np.float64)
    for mp in mask_paths:
        mask = nib.load(str(mp)).get_fdata().astype(np.uint8)
        for c in range(n_classes):
            counts[c] += np.sum(mask == c)
    total = counts.sum()
    weights = total / (n_classes * (counts + 1e-6))
    print(f"  Class weights: background={weights[0]:.3f}, left={weights[1]:.3f}, right={weights[2]:.3f}")
    print(f"  Class counts:  background={int(counts[0]):,}, left={int(counts[1]):,}, right={int(counts[2]):,}")
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE)


class DiceLoss(nn.Module):
    def __init__(self, n_classes=3, smooth=1e-6):
        super().__init__()
        self.n_classes = n_classes
        self.smooth = smooth

    def forward(self, pred, target):
        pred_softmax = F.softmax(pred, dim=1)
        target_onehot = F.one_hot(target, self.n_classes).permute(0, 3, 1, 2).float()
        dice = 0.0
        for c in range(1, self.n_classes):
            pred_c = pred_softmax[:, c]
            target_c = target_onehot[:, c]
            inter = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            dice += 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)
        return dice / (self.n_classes - 1)


def combined_loss(pred, target, class_weights=None):
    ce = F.cross_entropy(pred, target, weight=class_weights)
    dl = DiceLoss(n_classes=pred.shape[1])(pred, target)
    return ce + dl


@torch.no_grad()
def dice_score_per_class(pred, target, n_classes=3):
    pred_labels = pred.argmax(dim=1)
    scores = {}
    for c in range(1, n_classes):
        pred_c = (pred_labels == c).float()
        target_c = (target == c).float()
        inter = (pred_c * target_c).sum().item()
        union = pred_c.sum().item() + target_c.sum().item()
        scores[f"class_{c}"] = (2.0 * inter + 1e-6) / (union + 1e-6)
    scores["mean"] = np.mean([v for k, v in scores.items()])
    return scores


def find_patient_splits(data_dir, train_ratio=0.7, val_ratio=0.15):
    ct_files = sorted(data_dir.glob("*_ct.nii.gz"))
    patients = []
    for ct_file in ct_files:
        base = ct_file.name.replace("_ct.nii.gz", "")
        mask_file = data_dir / f"{base}_mask.nii.gz"
        if mask_file.exists():
            patients.append((ct_file, mask_file))
    print(f"Total volumes: {len(patients)}")
    n = len(patients)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    random.shuffle(patients)
    train = patients[:n_train]
    val = patients[n_train:n_train + n_val]
    test = patients[n_train + n_val:]
    print(f"Split: {len(train)} train, {len(val)} val, {len(test)} test")
    return train, val, test


def train_epoch(model, loader, optimizer, epoch, n_epochs, class_weights, scaler, grad_accumulation_steps, use_amp):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{n_epochs} [Train]", leave=False)
    for i, (ct, mask) in enumerate(pbar):
        ct, mask = ct.to(DEVICE), mask.to(DEVICE)
        
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(ct)
            loss = combined_loss(pred, mask, class_weights)
            loss = loss / grad_accumulation_steps
            
        scaler.scale(loss).backward()
        
        if (i + 1) % grad_accumulation_steps == 0 or (i + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        total_loss += loss.item() * grad_accumulation_steps
        pbar.set_postfix(loss=f"{loss.item() * grad_accumulation_steps:.4f}")
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, name="Val", use_amp=True):
    model.eval()
    total_loss = 0.0
    dice_scores = {}
    count = 0
    if len(loader) == 0:
        return 0.0, {"mean": 0.0, "class_1": 0.0, "class_2": 0.0}
    pbar = tqdm(loader, desc=f"[{name}]", leave=False)
    for ct, mask in pbar:
        ct, mask = ct.to(DEVICE), mask.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(ct)
            loss = combined_loss(pred, mask)
        total_loss += loss.item()
        ds = dice_score_per_class(pred, mask)
        for k, v in ds.items():
            dice_scores[k] = dice_scores.get(k, 0.0) + v
        count += 1
    avg_loss = total_loss / len(loader)
    for k in dice_scores:
        dice_scores[k] /= max(1, count)
    return avg_loss, dice_scores




def log_gpu():
    if DEVICE.type == "cuda":
        alloc = torch.cuda.memory_allocated() / 1e6
        cached = torch.cuda.memory_reserved() / 1e6
        return f"GPU={alloc:.0f}MB/{cached:.0f}MB"
    return "GPU=N/A"


def main():
    checkpoint_path = MODELS_DIR / "best_model.pth"
    force = "--force" in sys.argv

    train_pairs, val_pairs, test_pairs = find_patient_splits(PROCESSED_DIR)

    if len(train_pairs) == 0:
        print("ERROR: No training data found. Run prepare_data.py first.")
        return

    train_ct, train_mask = zip(*train_pairs)
    
    if not val_pairs:
        print("  [INFO] No separate validation data available; using training set for validation.")
        val_ct, val_mask = train_ct, train_mask
    else:
        val_ct, val_mask = zip(*val_pairs)
        
    if not test_pairs:
        print("  [INFO] No separate test data available; using training set for test evaluation.")
        test_ct, test_mask = train_ct, train_mask
    else:
        test_ct, test_mask = zip(*test_pairs)


    print("\nComputing class weights...")
    class_weights = compute_class_weights(list(train_mask))

    print("\nLoading datasets...")
    train_dataset = TMJSliceDataset(list(train_ct), list(train_mask), augment=True)
    val_dataset = TMJSliceDataset(list(val_ct), list(val_mask), augment=False)
    test_dataset = TMJSliceDataset(list(test_ct), list(test_mask), augment=False)

    def pad_collate(batch):
        imgs, masks = zip(*batch)
        dims = [(img.shape[1], img.shape[2]) for img in imgs]
        max_h = max(d[0] for d in dims)
        max_w = max(d[1] for d in dims)
        padded_imgs, padded_masks = [], []
        for img, mask in zip(imgs, masks):
            _, h, w = img.shape
            pad_h = max_h - h
            pad_w = max_w - w
            padded_imgs.append(F.pad(img, (0, pad_w, 0, pad_h), mode="constant", value=0))
            padded_masks.append(F.pad(mask.unsqueeze(0), (0, pad_w, 0, pad_h), mode="constant", value=0).squeeze(0))
        return torch.stack(padded_imgs, dim=0), torch.stack(padded_masks, dim=0)

    # Detect VRAM and configure adaptive training parameters
    vram_gb = 0.0
    if DEVICE.type == "cuda":
        try:
            vram_bytes = torch.cuda.get_device_properties(DEVICE).total_memory
            vram_gb = vram_bytes / (1024 ** 3)
            print(f"Detected GPU VRAM: {vram_gb:.2f} GB")
        except Exception as e:
            print(f"Could not query GPU properties: {e}")
            vram_gb = 4.0
    else:
        print("Using CPU for training.")

    # Adaptive parameter selection
    batch_size = 8
    grad_accumulation_steps = 1
    use_amp = True
    use_checkpoint = False

    if DEVICE.type == "cuda":
        if vram_gb < 2.5:
            batch_size = 1
            grad_accumulation_steps = 8
            use_amp = True
            use_checkpoint = True
            print("  [ADAPTIVE] Low VRAM detected (< 2.5GB). Optimizing for 2GB VRAM:")
            print("             Batch Size = 1 | Grad Accumulation = 8 | AMP = Enabled | Checkpointing = Enabled")
        elif vram_gb < 4.5:
            batch_size = 2
            grad_accumulation_steps = 4
            use_amp = True
            use_checkpoint = True
            print("  [ADAPTIVE] Mid-Low VRAM detected (< 4.5GB). Optimizing:")
            print("             Batch Size = 2 | Grad Accumulation = 4 | AMP = Enabled | Checkpointing = Enabled")
        elif vram_gb < 7.5:
            batch_size = 4
            grad_accumulation_steps = 2
            use_amp = True
            use_checkpoint = False
            print("  [ADAPTIVE] Mid VRAM detected (< 7.5GB). Optimizing:")
            print("             Batch Size = 4 | Grad Accumulation = 2 | AMP = Enabled | Checkpointing = Disabled")
        else:
            batch_size = 8
            grad_accumulation_steps = 1
            use_amp = True
            use_checkpoint = False
            print("  [ADAPTIVE] High VRAM detected (>= 7.5GB). Using default parameters:")
            print("             Batch Size = 8 | Grad Accumulation = 1 | AMP = Enabled | Checkpointing = Disabled")
    else:
        batch_size = 2
        grad_accumulation_steps = 4
        use_amp = False
        use_checkpoint = False
        print("  [ADAPTIVE] CPU training: Batch Size = 2 | Grad Accumulation = 4 | AMP = Disabled")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, collate_fn=pad_collate)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=pad_collate)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=pad_collate)

    model = UNet2D(in_channels=1, out_channels=3).to(DEVICE)
    model.use_checkpoint = use_checkpoint

    if checkpoint_path.exists() and not force:
        print(f"\nResuming from checkpoint: {checkpoint_path.name}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
        print("  Weights loaded successfully")

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: Attention UNet2D ({total_params:,} params, {trainable:,} trainable)")
    print(f"Batch size: {batch_size} (Effective batch size: {batch_size * grad_accumulation_steps})")

    n_epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(f"Max epochs: {n_epochs}")

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_loss = float("inf")
    patience = 6
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_dice_mean": [], "val_dice_left": [], "val_dice_right": [], "lr": []}

    print(f"\n{'='*60}")
    print(f"STARTING TRAINING ({n_epochs} max epochs)")
    print(f"{'='*60}\n")

    train_start = time.time()
    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, epoch, n_epochs, class_weights, scaler, grad_accumulation_steps, use_amp)
        val_loss, val_dice = validate(model, val_loader, "Val", use_amp=use_amp)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        elapsed = time.time() - epoch_start
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice_mean"].append(val_dice.get("mean", 0))
        history["val_dice_left"].append(val_dice.get("class_1", 0))
        history["val_dice_right"].append(val_dice.get("class_2", 0))
        history["lr"].append(current_lr)

        print(f"Epoch {epoch:3d}/{n_epochs} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"Dice L:{val_dice.get('class_1',0):.4f} R:{val_dice.get('class_2',0):.4f} | "
              f"lr={current_lr:.2e} | {elapsed:.1f}s | {log_gpu()}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODELS_DIR / "best_model.pth")
            print(f"  >>> Saved best model (val_loss={val_loss:.4f}, dice_mean={val_dice.get('mean',0):.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break

        # Periodic memory cleanup
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    total_train_time = time.time() - train_start
    print(f"\nTraining completed in {total_train_time/60:.1f} minutes")

    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pth", weights_only=True))

    if test_pairs:
        print("\n--- Test Set Evaluation ---")
        test_loss, test_dice = validate(model, test_loader, "Test", use_amp=use_amp)
        print(f"Test loss={test_loss:.4f}")
        print(f"Test Dice - Left: {test_dice.get('class_1',0):.4f}, Right: {test_dice.get('class_2',0):.4f}, Mean: {test_dice.get('mean',0):.4f}")


    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=1)
    axes[0].plot(history["val_loss"], label="Val Loss", linewidth=1)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].set_title("Loss Curves")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(history["val_dice_left"], label="Left TMJ", linewidth=1)
    axes[1].plot(history["val_dice_right"], label="Right TMJ", linewidth=1)
    axes[1].plot(history["val_dice_mean"], label="Mean", linewidth=1)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].legend()
    axes[1].set_title("Validation Dice Scores")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "training_curves.png", dpi=150)
    print(f"\nTraining curves saved to {MODELS_DIR / 'training_curves.png'}")

    summary = {
        "seed": SEED,
        "model": "Attention UNet2D",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "total_params": total_params,
        "trainable_params": trainable,
        "batch_size": batch_size,
        "epochs_completed": epoch,
        "total_train_time_min": round(total_train_time / 60, 1),
        "class_weights": class_weights.tolist(),
        "best_val_loss": best_val_loss,
        "test_dice_left": test_dice.get("class_1", 0) if test_pairs else None,
        "test_dice_right": test_dice.get("class_2", 0) if test_pairs else None,
        "test_dice_mean": test_dice.get("mean", 0) if test_pairs else None,
        **history,
    }
    with open(MODELS_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nBest model: {MODELS_DIR / 'best_model.pth'}")
    print("Done!")


if __name__ == "__main__":
    main()
