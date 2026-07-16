import zipfile
import shutil
import time
import json
import hashlib
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import nibabel as nib
from tqdm import tqdm
import pandas as pd

ZIPS_DIR = Path(".")
RAW_DATA_DIR = Path("raw_data")
PROCESSED_DIR = Path("data") / "processed"
TEMP_DIR = Path("data") / "_temp_extract"
CACHE_FILE = PROCESSED_DIR / ".cache.json"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


PADDING = 30


def file_sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_cache():
    if CACHE_FILE.exists():
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def extract_zip(zip_path, extract_dir):
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def find_nrrd_files(directory, exclude_seg=False):
    nrrd_files = list(Path(directory).rglob("*.nrrd"))
    if exclude_seg:
        nrrd_files = [f for f in nrrd_files if "seg" not in f.name.lower()]
    return nrrd_files


def crop_to_mask(ct_arr, mask_arr, padding=PADDING):
    ys, xs, zs = np.where(mask_arr > 0)
    if len(ys) == 0:
        return ct_arr, mask_arr, (0, 0, 0, 0, 0, 0)
    y_min = max(0, int(ys.min()) - padding)
    y_max = min(mask_arr.shape[0], int(ys.max()) + padding + 1)
    x_min = max(0, int(xs.min()) - padding)
    x_max = min(mask_arr.shape[1], int(xs.max()) + padding + 1)
    z_min = max(0, int(zs.min()) - padding)
    z_max = min(mask_arr.shape[2], int(zs.max()) + padding + 1)
    ct_cropped = ct_arr[y_min:y_max, x_min:x_max, z_min:z_max]
    mask_cropped = mask_arr[y_min:y_max, x_min:x_max, z_min:z_max]
    bbox = (y_min, y_max, x_min, x_max, z_min, z_max)
    return ct_cropped, mask_cropped, bbox


def get_patient_hash(patient_name):
    # Check raw_data zip
    zip_file = RAW_DATA_DIR / f"{patient_name}.zip"
    if zip_file.exists():
        return file_sha256(zip_file)
        
    # Check raw_data dir
    patient_dir = RAW_DATA_DIR / patient_name
    if patient_dir.exists() and patient_dir.is_dir():
        hasher = hashlib.sha256()
        # Find all files recursively in the patient directory, sorted by path
        files = sorted(list(patient_dir.rglob("*")))
        for f in files:
            if f.is_file():
                rel_path = f.relative_to(patient_dir).as_posix()
                size = f.stat().st_size
                mtime = f.stat().st_mtime
                hasher.update(f"{rel_path}|{size}|{mtime}".encode("utf-8"))
        return hasher.hexdigest()
        
    # Check old format
    left_zip = ZIPS_DIR / f"{patient_name} Left.zip"
    right_zip = ZIPS_DIR / f"{patient_name} Right.zip"
    left_hash = file_sha256(left_zip) if left_zip.exists() else ""
    right_hash = file_sha256(right_zip) if right_zip.exists() else ""
    return left_hash + right_hash


def process_patient(patient_name, cache):
    t0 = time.time()
    
    zip_hash = get_patient_hash(patient_name)
    if not zip_hash:
        print(f"  [SKIP] No data found for {patient_name}")
        return None

    ct_out = PROCESSED_DIR / f"{patient_name}_ct.nii.gz"
    mask_out = PROCESSED_DIR / f"{patient_name}_mask.nii.gz"
    cached = cache.get(patient_name, {})
    if cached.get("zip_hash") == zip_hash and ct_out.exists() and mask_out.exists():
        print(f"  [CACHED] {patient_name} — unchanged, skipping")
        return cached.get("result")

    patient_dir = None
    temp_extracted = False

    raw_patient_dir = RAW_DATA_DIR / patient_name
    raw_patient_zip = RAW_DATA_DIR / f"{patient_name}.zip"
    left_zip = ZIPS_DIR / f"{patient_name} Left.zip"
    right_zip = ZIPS_DIR / f"{patient_name} Right.zip"

    if raw_patient_dir.is_dir():
        patient_dir = raw_patient_dir
    elif raw_patient_zip.exists():
        patient_dir = TEMP_DIR / patient_name
        shutil.rmtree(patient_dir, ignore_errors=True)
        patient_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Extracting zip: {raw_patient_zip.name} to {patient_dir}")
        extract_zip(raw_patient_zip, patient_dir)
        temp_extracted = True
    elif left_zip.exists() or right_zip.exists():
        patient_dir = TEMP_DIR / patient_name
        shutil.rmtree(patient_dir, ignore_errors=True)
        patient_dir.mkdir(parents=True, exist_ok=True)
        if left_zip.exists():
            extract_zip(left_zip, patient_dir / "Left")
        if right_zip.exists():
            extract_zip(right_zip, patient_dir / "Right")
        temp_extracted = True
    else:
        print(f"  [SKIP] No data found for {patient_name}")
        return None

    # Locate subdirectories or files for Left and Right
    subdirs = [d for d in patient_dir.rglob("*") if d.is_dir()]
    left_subdirs = [d for d in subdirs if "left" in d.name.lower()]
    right_subdirs = [d for d in subdirs if "right" in d.name.lower()]

    left_dir = left_subdirs[0] if left_subdirs else None
    right_dir = right_subdirs[0] if right_subdirs else None

    # Find Left volume and seg
    left_vol = []
    left_seg = []
    if left_dir:
        left_vol = find_nrrd_files(left_dir, exclude_seg=True)
        left_seg = [f for f in find_nrrd_files(left_dir) if "seg" in f.name.lower()]
    else:
        # Fallback to general search in patient_dir
        left_vol = [f for f in find_nrrd_files(patient_dir, exclude_seg=True) if "left" in f.name.lower() or "left" in f.parent.name.lower()]
        left_seg = [f for f in find_nrrd_files(patient_dir) if "seg" in f.name.lower() and ("left" in f.name.lower() or "left" in f.parent.name.lower())]

    # Find Right volume and seg
    right_vol = []
    right_seg = []
    if right_dir:
        right_vol = find_nrrd_files(right_dir, exclude_seg=True)
        right_seg = [f for f in find_nrrd_files(right_dir) if "seg" in f.name.lower()]
    else:
        # Fallback to general search in patient_dir
        right_vol = [f for f in find_nrrd_files(patient_dir, exclude_seg=True) if "right" in f.name.lower() or "right" in f.parent.name.lower()]
        right_seg = [f for f in find_nrrd_files(patient_dir) if "seg" in f.name.lower() and ("right" in f.name.lower() or "right" in f.parent.name.lower())]

    ct_img = None
    left_arr = None
    right_arr = None
    spacing = None
    origin = None
    direction = None

    if left_vol:
        try:
            ct_img = sitk.ReadImage(str(left_vol[0]))
            spacing = ct_img.GetSpacing()
            origin = ct_img.GetOrigin()
            direction = ct_img.GetDirection()
        except Exception as e:
            print(f"  [ERROR] Reading left volume: {e}")
        if left_seg:
            try:
                left_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(left_seg[0])))
                print(f"  Left mask: {left_arr.shape}")
            except Exception as e:
                print(f"  [ERROR] Reading left mask: {e}")
    else:
        print(f"  [INFO] Left volume/mask not found for {patient_name}")

    if right_vol:
        try:
            img = sitk.ReadImage(str(right_vol[0]))
            if ct_img is None:
                ct_img = img
                spacing = ct_img.GetSpacing()
                origin = ct_img.GetOrigin()
                direction = ct_img.GetDirection()
        except Exception as e:
            print(f"  [ERROR] Reading right volume: {e}")
        if right_seg:
            try:
                right_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(right_seg[0])))
                print(f"  Right mask: {right_arr.shape}")
            except Exception as e:
                print(f"  [ERROR] Reading right mask: {e}")
    else:
        print(f"  [INFO] Right volume/mask not found for {patient_name}")

    if ct_img is None:
        print(f"  [SKIP] No CT volume found for {patient_name}")
        if temp_extracted:
            shutil.rmtree(patient_dir, ignore_errors=True)
        return None

    ct_arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    if left_arr is None:
        left_arr = np.zeros_like(ct_arr, dtype=np.uint8)
    if right_arr is None:
        right_arr = np.zeros_like(ct_arr, dtype=np.uint8)

    print(f"  Full CT shape: {ct_arr.shape}, spacing={spacing}, size_mb={ct_arr.nbytes / 1e6:.1f}MB")

    merged = np.zeros_like(left_arr, dtype=np.uint8)
    merged[left_arr > 0] = 1
    right_only = (right_arr > 0) & (left_arr == 0)
    merged[right_only] = 2

    ct_cropped, merged_cropped, bbox = crop_to_mask(ct_arr, merged)
    y_min, y_max, x_min, x_max, z_min, z_max = bbox
    reduction = (1 - ct_cropped.nbytes / ct_arr.nbytes) * 100

    print(f"  Cropped shape: {ct_cropped.shape}, reduction={reduction:.0f}%")
    print(f"  Bbox: y=[{y_min}:{y_max}], x=[{x_min}:{x_max}], z=[{z_min}:{z_max}]")

    affine = np.eye(4)
    for i in range(3):
        for j in range(3):
            affine[i, j] = direction[i * 3 + j] * spacing[j]
    affine[:3, 3] = origin

    ct_nii = nib.Nifti1Image(ct_cropped, affine)
    ct_nii.header.set_zooms(spacing)
    nib.save(ct_nii, PROCESSED_DIR / f"{patient_name}_ct.nii.gz")

    mask_nii = nib.Nifti1Image(merged_cropped.astype(np.uint8), affine)
    mask_nii.header.set_zooms(spacing)
    nib.save(mask_nii, PROCESSED_DIR / f"{patient_name}_mask.nii.gz")

    left_voxels = int(np.sum(merged_cropped == 1))
    right_voxels = int(np.sum(merged_cropped == 2))
    voxel_vol = np.prod(spacing)
    left_mm3 = left_voxels * voxel_vol
    right_mm3 = right_voxels * voxel_vol

    elapsed = time.time() - t0
    print(f"  Volumes: Left={left_mm3/1000:.2f}cm3, Right={right_mm3/1000:.2f}cm3 | Done in {elapsed:.1f}s")

    if temp_extracted:
        shutil.rmtree(patient_dir, ignore_errors=True)

    result = {
        "patient": patient_name,
        "left_voxels": left_voxels,
        "right_voxels": right_voxels,
        "left_vol_mm3": round(left_mm3, 1),
        "right_vol_mm3": round(right_mm3, 1),
        "left_vol_cm3": round(left_mm3 / 1000, 2),
        "right_vol_cm3": round(right_mm3 / 1000, 2),
        "full_shape": str(ct_arr.shape),
        "crop_shape": str(ct_cropped.shape),
        "reduction_pct": round(reduction, 0),
    }

    cache[patient_name] = {"zip_hash": zip_hash, "result": result}
    save_cache(cache)
    return result


def main():
    t_start = time.time()
    
    patient_set = set()
    
    # 1. Check raw_data directory
    if RAW_DATA_DIR.exists():
        for path in RAW_DATA_DIR.iterdir():
            if path.is_dir():
                if not path.name.startswith(".") and not path.name.startswith("_"):
                    patient_set.add(path.name)
            elif path.suffix.lower() == ".zip":
                patient_set.add(path.stem)
                
    # 2. Check ZIPS_DIR (current directory) for old zip files
    zip_files = sorted(ZIPS_DIR.glob("*.zip"))
    for zf in zip_files:
        name = zf.stem
        for suffix in [" Left", " Right"]:
            if name.endswith(suffix):
                patient_set.add(name[: -len(suffix)])
                break

    patients = sorted(patient_set)
    print(f"Found {len(patients)} patients: {patients}\n")

    cache = load_cache()
    all_results = []
    for patient in tqdm(patients, desc="Processing patients"):
        result = process_patient(patient, cache)
        if result:
            all_results.append(result)

    total_time = time.time() - t_start

    if all_results:
        df = pd.DataFrame(all_results)
        csv_path = PROCESSED_DIR / "tmj_volumes_raw.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n{'='*60}")
        print(f"SUMMARY: {len(all_results)} patients processed in {total_time:.0f}s")
        print(f"{'='*60}")
        print(df.to_string(index=False))
        print(f"\nNIfTI files saved to: {PROCESSED_DIR.resolve()}")


if __name__ == "__main__":
    main()

