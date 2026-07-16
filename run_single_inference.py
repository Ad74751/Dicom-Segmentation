import argparse
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk
import nibabel as nib
from pathlib import Path
from scipy.ndimage import label as connected_components

from model import UNet2D

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def main():
    parser = argparse.ArgumentParser(description="Run single volume TMJ inference")
    parser.add_argument("--ct", type=str, required=True, help="Path to input CT volume (.nrrd or .nii.gz)")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model weights (.pth)")
    parser.add_argument("--output", type=str, required=True, help="Path to save predicted mask (.nii.gz)")
    args = parser.parse_args()

    ct_path = Path(args.ct)
    model_path = Path(args.model)
    out_path = Path(args.output)

    if not ct_path.exists():
        print(f"ERROR: Input CT scan not found at {ct_path}")
        sys.exit(1)
    if not model_path.exists():
        print(f"ERROR: Model checkpoint not found at {model_path}")
        sys.exit(1)

    print(f"Device: {DEVICE}")
    print(f"Loading model from: {model_path.name}")
    model = UNet2D(in_channels=1, out_channels=3).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    temp_nii_path = None
    if ct_path.suffix.lower() == ".nrrd":
        print("Input is NRRD. Converting to temporary NIfTI for consistent orientation...")
        temp_nii_path = out_path.parent / f"_temp_input_{int(time.time())}.nii.gz"
        try:
            img = sitk.ReadImage(str(ct_path))
            sitk.WriteImage(img, str(temp_nii_path))
            ct_to_load = temp_nii_path
        except Exception as e:
            print(f"ERROR: Failed to convert NRRD to NIfTI: {e}")
            sys.exit(1)
    else:
        ct_to_load = ct_path

    print("Loading image with Nibabel...")
    try:
        ct_nii = nib.load(str(ct_to_load))
        ct_data = ct_nii.get_fdata().astype(np.float32)
        spacing = ct_nii.header.get_zooms()
        affine = ct_nii.affine
    except Exception as e:
        print(f"ERROR: Failed to load NIfTI image: {e}")
        if temp_nii_path and temp_nii_path.exists():
            temp_nii_path.unlink()
        sys.exit(1)

    H, W, D = ct_data.shape
    print(f"Image dimensions: {H} x {W} x {D} | Spacing: {spacing}")

    ct_data = np.nan_to_num(ct_data, nan=0.0, posinf=0.0, neginf=0.0)
    ct_min, ct_max = ct_data.min(), ct_data.max()
    if ct_max > ct_min:
        ct_data = (ct_data - ct_min) / (ct_max - ct_min)

    pred_mask = np.zeros((H, W, D), dtype=np.uint8)

    t0 = time.time()
    for z in range(D):
        slice_2d = ct_data[:, :, z]
        slice_padded, (y0, y1, x0, x1) = pad_to_multiple(slice_2d)
        input_tensor = torch.from_numpy(slice_padded).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        
        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1)
            pred_labels = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            
        pred_mask[:, :, z] = pred_labels[y0:y1, x0:x1]
        
        if (z + 1) % 10 == 0 or (z + 1) == D:
            print(f"  Processed {z + 1}/{D} slices...")

    print("Post-processing (removing small connected components)...")
    pred_mask = remove_small_components(pred_mask, min_voxels=50)

    print(f"Saving prediction to: {out_path}")
    try:
        out_nii = nib.Nifti1Image(pred_mask, affine)
        out_nii.header.set_zooms(spacing)
        nib.save(out_nii, str(out_path))
    except Exception as e:
        print(f"ERROR: Failed to save output mask: {e}")
        if temp_nii_path and temp_nii_path.exists():
            temp_nii_path.unlink()
        sys.exit(1)

    # Clean up temp file
    if temp_nii_path and temp_nii_path.exists():
        temp_nii_path.unlink()

    # Compute volumes
    left_voxels = int(np.sum(pred_mask == 1))
    right_voxels = int(np.sum(pred_mask == 2))
    voxel_vol_mm3 = np.prod(spacing[:3])
    left_vol_cm3 = (left_voxels * voxel_vol_mm3) / 1000.0
    right_vol_cm3 = (right_voxels * voxel_vol_mm3) / 1000.0

    print("\n" + "="*50)
    print("INFERENCE SUMMARY")
    print("="*50)
    print(f"Time taken: {time.time() - t0:.1f}s")
    print(f"Left TMJ:  {left_voxels:>6} voxels -> {left_vol_cm3:.3f} cm3")
    print(f"Right TMJ: {right_voxels:>6} voxels -> {right_vol_cm3:.3f} cm3")
    print("="*50)

if __name__ == "__main__":
    main()
