import numpy as np
import nibabel as nib
from pathlib import Path
from skimage.measure import marching_cubes
import time

PROCESSED_DIR = Path("data") / "processed"
RESULTS_DIR = Path("results")
STL_DIR = Path("stl_files")
STL_DIR.mkdir(exist_ok=True)


def write_ascii_stl(vertices, faces, filename, solid_name):
    with open(filename, "w") as f:
        f.write(f"solid {solid_name}\n")
        for tri in faces:
            v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
            f.write(f"  facet normal {normal[0]:.6f} {normal[1]:.6f} {normal[2]:.6f}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}\n")
            f.write(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}\n")
            f.write(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def label_to_stl(mask_data, label_value, spacing, label_name):
    binary = (mask_data == label_value)
    voxels = np.sum(binary)
    if voxels == 0:
        return None
    verts, faces, _, _ = marching_cubes(binary, level=0.5, spacing=spacing)
    return verts, faces, voxels


def process_patient(base_name, ct_nii, mask_nii, prefix, stl_dir):
    mask_data = mask_nii.get_fdata().astype(np.uint8)
    spacing = ct_nii.header.get_zooms()[:3]

    left = label_to_stl(mask_data, 1, spacing, f"{base_name}_{prefix}_left")
    right = label_to_stl(mask_data, 2, spacing, f"{base_name}_{prefix}_right")

    if left:
        verts, faces, voxels = left
        stl_path = stl_dir / f"{base_name}_{prefix}_left.stl"
        write_ascii_stl(verts, faces, stl_path, f"{base_name}_{prefix}_left")
        print(f"  Left:  {stl_path.name}  ({voxels} voxels, {len(faces)} faces)")
    else:
        print(f"  Left:  no voxels found")

    if right:
        verts, faces, voxels = right
        stl_path = stl_dir / f"{base_name}_{prefix}_right.stl"
        write_ascii_stl(verts, faces, stl_path, f"{base_name}_{prefix}_right")
        print(f"  Right: {stl_path.name}  ({voxels} voxels, {len(faces)} faces)")
    else:
        print(f"  Right: no voxels found")


def main():
    ct_files = sorted(PROCESSED_DIR.glob("*_ct.nii.gz"))

    all_stl_exist = True
    for ct_path in ct_files:
        base = ct_path.name.replace("_ct.nii.gz", "")
        for side in ["left", "right"]:
            for prefix in ["actual", "pred"]:
                stl = STL_DIR / f"{base}_{prefix}_{side}.stl"
                if not stl.exists():
                    all_stl_exist = False
    if all_stl_exist and ct_files:
        print(f"All STL files already exist in '{STL_DIR}/' — skipping")
        return

    total_start = time.time()

    for ct_path in ct_files:
        base = ct_path.name.replace("_ct.nii.gz", "")
        mask_path = PROCESSED_DIR / f"{base}_mask.nii.gz"
        pred_path = RESULTS_DIR / f"{base}_pred_mask.nii.gz"

        print(f"\n{'='*55}")
        print(f"Patient: {base}")

        ct_nii = nib.load(str(ct_path))

        print("  --- Ground truth ---")
        if mask_path.exists():
            mask_nii = nib.load(str(mask_path))
            process_patient(base, ct_nii, mask_nii, "actual", STL_DIR)
        else:
            print("  Ground truth mask not found")

        print("  --- Predicted ---")
        if pred_path.exists():
            pred_nii = nib.load(str(pred_path))
            process_patient(base, ct_nii, pred_nii, "pred", STL_DIR)
        else:
            print(f"  Prediction mask not found (run predict_and_volume.py first)")

    total = time.time() - total_start
    print(f"\n{'='*55}")
    print(f"Done! STL files saved in '{STL_DIR}/' ({total:.0f}s)")


if __name__ == "__main__":
    main()
