import numpy as np
import nibabel as nib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

PROCESSED_DIR = Path("data") / "processed"
RESULTS_DIR = Path("results")
COMPARE_DIR = Path("comparison")
COMPARE_DIR.mkdir(exist_ok=True)


def make_overlay(ct_slice, mask_slice, side_label, alpha=0.4):
    ct_norm = (ct_slice - ct_slice.min()) / max(ct_slice.max() - ct_slice.min(), 1e-6)
    rgb = np.stack([ct_norm] * 3, axis=-1)
    overlay = np.zeros_like(rgb)
    color = [1, 0.27, 0.27] if side_label == 1 else [0.27, 0.27, 1]
    overlay[mask_slice == side_label] = color
    blended = rgb * (1 - alpha) + overlay * alpha
    return np.clip(blended, 0, 1)


def make_error_map(ct_slice, truth_slice, pred_slice, side_label):
    ct_norm = (ct_slice - ct_slice.min()) / max(ct_slice.max() - ct_slice.min(), 1e-6)
    rgb = np.stack([ct_norm] * 3, axis=-1)
    t = (truth_slice == side_label)
    p = (pred_slice == side_label)
    rgb[t & p] = [0, 0.8, 0]
    rgb[~t & p] = [1, 0, 0]
    rgb[t & ~p] = [0, 0, 1]
    return rgb


def select_key_slices(mask_data, side_label, n_slices=6):
    z_indices = np.arange(mask_data.shape[-1])
    side_slices = [z for z in z_indices if np.any(mask_data[:, :, z] == side_label)]
    if len(side_slices) <= n_slices:
        return side_slices
    step = max(1, len(side_slices) // n_slices)
    selected = side_slices[::step][:n_slices]
    return selected


def compare_side(base_name, side_label, side_name):
    ct_path = PROCESSED_DIR / f"{base_name}_ct.nii.gz"
    truth_path = PROCESSED_DIR / f"{base_name}_mask.nii.gz"
    pred_path = RESULTS_DIR / f"{base_name}_pred_mask.nii.gz"

    ct = nib.load(str(ct_path)).get_fdata().astype(np.float32)
    truth = nib.load(str(truth_path)).get_fdata().astype(np.uint8)
    pred = nib.load(str(pred_path)).get_fdata().astype(np.uint8)

    ct_min, ct_max = ct.min(), ct.max()
    if ct_max > ct_min:
        ct = (ct - ct_min) / (ct_max - ct_min)

    z_slices = select_key_slices(truth, side_label, n_slices=6)
    if not z_slices:
        print(f"  {side_name}: no voxels found")
        return

    n_cols = 4
    n_rows = len(z_slices)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, z in enumerate(z_slices):
        ct_slice = ct[:, :, z]
        truth_slice = truth[:, :, z]
        pred_slice = pred[:, :, z]

        axes[i, 0].imshow(ct_slice, cmap="gray")
        axes[i, 0].set_title(f"CT z={z}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(make_overlay(ct_slice, truth_slice, side_label))
        axes[i, 1].set_title(f"Ground Truth ({side_name})")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(make_overlay(ct_slice, pred_slice, side_label))
        axes[i, 2].set_title(f"Predicted ({side_name})")
        axes[i, 2].axis("off")

        axes[i, 3].imshow(make_error_map(ct_slice, truth_slice, pred_slice, side_label))
        axes[i, 3].set_title("Error (green=TP, red=FP, blue=FN)")
        axes[i, 3].axis("off")

    plt.suptitle(f"{base_name} - {side_name} TMJ", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = COMPARE_DIR / f"{base_name}_{side_name}_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name} ({len(z_slices)} slices)")


def compare_top_view(base_name):
    ct_path = PROCESSED_DIR / f"{base_name}_ct.nii.gz"
    truth_path = PROCESSED_DIR / f"{base_name}_mask.nii.gz"
    pred_path = RESULTS_DIR / f"{base_name}_pred_mask.nii.gz"

    ct = nib.load(str(ct_path)).get_fdata().astype(np.float32)
    truth = nib.load(str(truth_path)).get_fdata().astype(np.uint8)
    pred = nib.load(str(pred_path)).get_fdata().astype(np.uint8)

    ct_mip = ct.max(axis=-1)
    ct_min, ct_max = ct_mip.min(), ct_mip.max()
    if ct_max > ct_min:
        ct_mip = (ct_mip - ct_min) / (ct_max - ct_min)

    def mip_overlay(mask, side_label):
        mask_mip = (mask.max(axis=-1) == side_label).astype(np.uint8)
        rgb = np.stack([ct_mip] * 3, axis=-1)
        color = [1, 0.27, 0.27] if side_label == 1 else [0.27, 0.27, 1]
        overlay = np.zeros_like(rgb)
        overlay[mask_mip == 1] = color
        blended = rgb * 0.5 + overlay * 0.5
        return np.clip(blended, 0, 1)

    truth_left_mip = (truth.max(axis=-1) == 1).astype(np.uint8)
    truth_right_mip = (truth.max(axis=-1) == 2).astype(np.uint8)
    pred_left_mip = (pred.max(axis=-1) == 1).astype(np.uint8)
    pred_right_mip = (pred.max(axis=-1) == 2).astype(np.uint8)

    truth_both = np.zeros_like(truth_left_mip)
    truth_both[truth_left_mip == 1] = 1
    truth_both[truth_right_mip == 1] = 2

    pred_both = np.zeros_like(pred_left_mip)
    pred_both[pred_left_mip == 1] = 1
    pred_both[pred_right_mip == 1] = 2

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(ct_mip, cmap="gray")
    axes[0, 0].set_title("CT MIP (Top View)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(make_overlay_mip(ct_mip, truth_left_mip, truth_right_mip))
    axes[0, 1].set_title("Ground Truth MIP")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(make_overlay_mip(ct_mip, pred_left_mip, pred_right_mip))
    axes[0, 2].set_title("Predicted MIP")
    axes[0, 2].axis("off")

    axes[1, 0].axis("off")

    def mip_error(truth_mip, pred_mip):
        rgb = np.stack([ct_mip] * 3, axis=-1)
        tp = (truth_mip > 0) & (pred_mip > 0)
        fp = (truth_mip == 0) & (pred_mip > 0)
        fn = (truth_mip > 0) & (pred_mip == 0)
        rgb[tp] = [0, 0.8, 0]
        rgb[fp] = [1, 0, 0]
        rgb[fn] = [0, 0, 1]
        return rgb

    axes[1, 1].imshow(mip_error(truth_both, pred_both))
    axes[1, 1].set_title("Error (green=TP, red=FP, blue=FN)")
    axes[1, 1].axis("off")

    axes[1, 2].axis("off")

    plt.suptitle(f"{base_name} - Top View (Axial MIP)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = COMPARE_DIR / f"{base_name}_topview.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def make_overlay_mip(ct_mip_norm, left_mip, right_mip, alpha=0.5):
    rgb = np.stack([ct_mip_norm] * 3, axis=-1)
    overlay = np.zeros_like(rgb)
    overlay[left_mip == 1] = [1, 0.27, 0.27]
    overlay[right_mip == 1] = [0.27, 0.27, 1]
    blended = rgb * (1 - alpha) + overlay * alpha
    return np.clip(blended, 0, 1)


def main():
    ct_files = sorted(PROCESSED_DIR.glob("*_ct.nii.gz"))
    total_start = time.time()

    for ct_path in ct_files:
        base = ct_path.name.replace("_ct.nii.gz", "")
        pred_path = RESULTS_DIR / f"{base}_pred_mask.nii.gz"
        if not pred_path.exists():
            print(f"\n{base}  [SKIP] no prediction")
            continue
        print(f"\n{base}")
        compare_side(base, 1, "Left")
        compare_side(base, 2, "Right")
        compare_top_view(base)

    print(f"\n{'='*50}")
    print(f"Comparison images saved to '{COMPARE_DIR}/' ({time.time()-total_start:.0f}s)")


if __name__ == "__main__":
    main()
