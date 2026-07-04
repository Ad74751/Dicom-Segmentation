import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import json
import time
from scipy.ndimage import label as connected_components

from model import UNet2D

PROCESSED_DIR = Path("data") / "processed"
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def remove_small_components(mask, min_voxels=50):
    result = np.zeros_like(mask)
    for class_label in [1, 2]:
        binary = (mask == class_label)
        labeled, num_features = connected_components(binary)
        for i in range(1, num_features + 1):
            component_voxels = np.sum(labeled == i)
            if component_voxels >= min_voxels:
                result[labeled == i] = class_label
    return result

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


def pad_to_multiple(arr, multiple=16):
    H, W = arr.shape
    new_h = ((H + multiple - 1) // multiple) * multiple
    new_w = ((W + multiple - 1) // multiple) * multiple
    if new_h == H and new_w == W:
        return arr, (0, H, 0, W)
    pad_h = new_h - H
    pad_w = new_w - W
    padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return padded, (0, H, 0, W)


def load_model(checkpoint_path):
    model = UNet2D(in_channels=1, out_channels=3).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded model: {checkpoint_path.name} ({n_params:,} params)")
    return model


def predict_volume(model, ct_nii_path):
    ct_nii = nib.load(str(ct_nii_path))
    ct_data = ct_nii.get_fdata().astype(np.float32)
    spacing = ct_nii.header.get_zooms()
    affine = ct_nii.affine
    H, W, D = ct_data.shape

    ct_data = np.nan_to_num(ct_data, nan=0.0, posinf=0.0, neginf=0.0)
    ct_min, ct_max = ct_data.min(), ct_data.max()
    if ct_max > ct_min:
        ct_data = (ct_data - ct_min) / (ct_max - ct_min)

    pred_mask = np.zeros((H, W, D), dtype=np.uint8)

    for z in tqdm(range(D), desc=f"  Slices", leave=False):
        slice_2d = ct_data[:, :, z]
        slice_padded, (y0, y1, x0, x1) = pad_to_multiple(slice_2d)

        input_tensor = torch.from_numpy(slice_padded).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1)
            pred_labels = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        pred_mask[:, :, z] = pred_labels[y0:y1, x0:x1]

    pred_mask = remove_small_components(pred_mask, min_voxels=50)

    return pred_mask, spacing, affine


def compute_volumes(pred_mask, spacing):
    left_voxels = int(np.sum(pred_mask == 1))
    right_voxels = int(np.sum(pred_mask == 2))
    voxel_vol_mm3 = np.prod(spacing)
    left_vol_mm3 = left_voxels * voxel_vol_mm3
    right_vol_mm3 = right_voxels * voxel_vol_mm3
    return {
        "left_voxels": left_voxels,
        "right_voxels": right_voxels,
        "left_vol_mm3": round(left_vol_mm3, 1),
        "right_vol_mm3": round(right_vol_mm3, 1),
        "left_vol_cm3": round(left_vol_mm3 / 1000, 2),
        "right_vol_cm3": round(right_vol_mm3 / 1000, 2),
    }


def main():
    csv_out = RESULTS_DIR / "tmj_volumes.csv"
    if csv_out.exists():
        existing = pd.read_csv(csv_out)
        ct_files = sorted(PROCESSED_DIR.glob("*_ct.nii.gz"))
        if len(existing) == len(ct_files):
            print(f"Results already exist: {csv_out} ({len(existing)} patients)")
            print("Delete results/ or remove tmj_volumes.csv to re-run.")
            print(existing.to_string(index=False))
            return

    checkpoint = MODELS_DIR / "best_model.pth"
    if not checkpoint.exists():
        print(f"Model not found at {checkpoint}")
        print("Run train.py first.")
        return

    model = load_model(checkpoint)

    ct_files = sorted(PROCESSED_DIR.glob("*_ct.nii.gz"))
    if not ct_files:
        print(f"No CT files found in {PROCESSED_DIR}. Run prepare_data.py first.")
        return

    total_start = time.time()
    all_results = []

    for ct_path in tqdm(ct_files, desc="Processing volumes"):
        base = ct_path.name.replace("_ct.nii.gz", "")
        print(f"\n{'-'*50}")
        print(f"Patient: {base}")

        vol_start = time.time()
        pred_mask, spacing, affine = predict_volume(model, ct_path)
        volumes = compute_volumes(pred_mask, spacing)

        pred_nii = nib.Nifti1Image(pred_mask.astype(np.uint8), affine)
        pred_nii.header.set_zooms(spacing)
        pred_path = RESULTS_DIR / f"{base}_pred_mask.nii.gz"
        nib.save(pred_nii, pred_path)

        elapsed = time.time() - vol_start
        result = {
            "patient": base,
            "shape": str(pred_mask.shape),
            **volumes,
        }
        all_results.append(result)

        print(f"  Left TMJ:  {volumes['left_voxels']:>6} voxels -> "
              f"{volumes['left_vol_mm3']:>8.1f} mm3 ({volumes['left_vol_cm3']:.2f} cm3)")
        print(f"  Right TMJ: {volumes['right_voxels']:>6} voxels -> "
              f"{volumes['right_vol_mm3']:>8.1f} mm3 ({volumes['right_vol_cm3']:.2f} cm3)")
        print(f"  Saved: {pred_path.name} | Time: {elapsed:.1f}s")

    total_time = time.time() - total_start

    if all_results:
        df = pd.DataFrame(all_results)
        csv_path = RESULTS_DIR / "tmj_volumes.csv"
        df.to_csv(csv_path, index=False)
        df.to_json(RESULTS_DIR / "tmj_volumes.json", orient="records", indent=2)

        print(f"\n{'='*60}")
        print(f"VOLUME SUMMARY ({total_time:.0f}s total)")
        print(f"{'='*60}")
        print(df.to_string(index=False))
        print(f"\nSaved to: {csv_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
