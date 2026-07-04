# TMJ Segmentation Pipeline

Temporomandibular Joint (TMJ) condyle segmentation from CT scans using a 2D Attention U-Net. The pipeline extracts left and right TMJ condyles, computes volumetric measurements, generates 3D printable STL meshes, and produces comparison visualizations.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Patient ZIPs<br/>(Left + Right NRRD)"] --> B["1. Prepare Data<br/><code>prepare_data.py</code>"]
    B --> C["Cropped NIfTI Volumes<br/>& Ground Truth Masks"]
    C --> D["2. Train Model<br/><code>train.py</code>"]
    D --> E["Model Weights<br/><code>best_model.pth</code>"]
    C --> F["3. Predict & Volume<br/><code>predict_and_volume.py</code>"]
    E --> F
    F --> G["Predicted Masks<br/>& Volume CSV"]
    G --> H["4. Generate STL<br/><code>masks_to_stl.py</code>"]
    G --> I["5. Compare Visual<br/><code>compare_visual.py</code>"]
    C --> H
    C --> I
    H --> J["STL Mesh Files<br/><code>stl_files/*.stl</code>"]
    I --> K["Comparison PNGs<br/><code>comparison/*.png</code>"]
```

---

## Directory Structure

```
Dicom/
├── *.zip                      # Patient data (Left + Right per patient)
├── prepare_data.py            # Step 1: Extract, crop, save NIfTI
├── train.py                   # Step 2: Train Attention U-Net
├── model.py                   # U-Net + Attention Gate definitions
├── predict_and_volume.py      # Step 3: Inference + volume computation
├── masks_to_stl.py            # Step 4: Marching cubes → STL
├── compare_visual.py          # Step 5: Side-by-side comparison images
├── gui_app.py                 # PyQt5 GUI for all steps + visualization
├── run_pipeline.bat           # CLI batch orchestrator
├── requirements.txt
├── data/
│   └── processed/             # NIfTI volumes + ground truth masks
│       ├── <patient>_ct.nii.gz
│       ├── <patient>_mask.nii.gz
│       └── tmj_volumes_raw.csv
├── models/
│   ├── best_model.pth         # Trained weights
│   ├── training_curves.png    # Loss & Dice plots
│   └── training_summary.json  # Full training history
├── results/
│   ├── <patient>_pred_mask.nii.gz
│   ├── tmj_volumes.csv
│   └── tmj_volumes.json
├── stl_files/
│   ├── <patient>_actual_left.stl
│   ├── <patient>_actual_right.stl
│   ├── <patient>_pred_left.stl
│   └── <patient>_pred_right.stl
└── comparison/
    ├── <patient>_Left_comparison.png
    ├── <patient>_Right_comparison.png
    └── <patient>_topview.png
```

---

## Setup

### Requirements

- Python 3.10+
- CUDA-capable GPU (training requires GPU)
- 8 GB+ VRAM recommended

### Installation

```bash
# Create virtual environment
uv venv

# Install core dependencies
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install numpy nibabel SimpleITK scipy scikit-image matplotlib tqdm pandas

# For the GUI
uv pip install PyQt5 pyqtgraph PyOpenGL
```

---

## Usage

### CLI Pipeline (`run_pipeline.bat`)

```batch
# Run all steps (skips completed ones)
run_pipeline.bat

# Force clean re-run everything
run_pipeline.bat --force
```

The pipeline runs 4 sequential steps:

| Step | Script | Description |
|------|--------|-------------|
| 1 | `prepare_data.py` | Extract ZIPs → crop CT to mask → save NIfTI |
| 2 | `train.py` [epochs] | Train Attention U-Net on 2D slices |
| 3 | `predict_and_volume.py` | Run inference → compute volumes |
| 4 | `masks_to_stl.py` | Marching cubes → ASCII STL files |

### GUI Application

```bash
.venv\Scripts\python.exe gui_app.py
```

The GUI provides 7 tabs:

| Tab | Function |
|-----|----------|
| **Pipeline** | Run individual steps or full pipeline with live log output |
| **Training Curves** | Loss & Dice plots from training history |
| **Volume Results** | Bar charts comparing predicted vs ground truth volumes |
| **Comparison Viewer** | Browse side-by-side comparison images |
| **Slice Viewer** | Scroll CT slices with ground truth / prediction overlay |
| **STL 3D Viewer** | Interactive 3D view of STL meshes with show/hide toggles |
| **STL Files** | List of generated STL files with sizes |

---

## Step-by-Step Detail

### Step 1: Data Preparation (`prepare_data.py`)

```mermaid
flowchart LR
    A["Patient Left.zip"] --> B["Extract NRRD"]
    C["Patient Right.zip"] --> D["Extract NRRD"]
    B --> E["SimpleITK Read<br/>CT Volume + Seg Mask"]
    D --> E
    E --> F["Merge Masks<br/>Left = 1, Right-only = 2"]
    F --> G["Crop to Mask BBox<br/>+ 30 voxel padding"]
    G --> H["Save NIfTI<br/>CT + Mask"]
    G --> I["Compute<br/>Ground Truth Volumes"]
    I --> J["tmj_volumes_raw.csv"]
```

- Reads NRRD files from patient ZIP archives
- Merges left/right segmentation masks (label 1 = left TMJ, label 2 = right TMJ)
- Crops the CT volume to the mask bounding box + 30 voxel padding to reduce data size (~95-99% reduction)
- Computes ground truth volumes from voxel counts × voxel spacing
- Caches results by ZIP file SHA256 hash to skip unchanged files

### Step 2: Training (`train.py`)

```mermaid
flowchart TD
    A["NIfTI Volumes"] --> B["TMJSliceDataset<br/>All 2D slices pooled"]
    B --> C["Split 70/15/15"]
    C --> D["Train Set<br/>+ Augmentations"]
    D --> E["Attention U-Net 2D"]
    E --> F["Combined Loss<br/>CE + Dice"]
    F --> G["Adam Optimizer<br/>LR=1e-4"]
    G --> H{"Best Val Loss?"}
    H -->|Yes| I["Save Checkpoint<br/>best_model.pth"]
    H -->|No| J["Patience Counter++"]
    J -->|≥6 epochs| K["Early Stop"]
    I --> L["Next Epoch"]
    L --> E
```

**Augmentations** (per slice, probabilistic):

| Augmentation | Probability | Details |
|---|---|---|
| Horizontal flip | 50% | Swaps left/right labels (1↔2) |
| Vertical flip | 50% | |
| Rotation | if angle > 0.5° | ±10° range |
| Elastic deformation | 15% | α=12, σ=4 |
| Gamma correction | 50% | γ ∈ [0.7, 1.3] |
| Brightness shift | 50% | ±0.05 |
| Gaussian noise | 50% | σ=0.02 |

**Loss:**
- Combined loss = `CrossEntropyLoss` (inverse-frequency class weights) + `DiceLoss` (classes 1 & 2 only)
- DiceLoss: `1 - (2·TP + ε) / (pred + target + ε)`, averaged over foreground classes

**Training params:**
- Adam, lr=1e-4, weight_decay=1e-5
- `ReduceLROnPlateau` scheduler (factor=0.5, patience=4)
- Batch size: 8
- Early stopping: 6 epochs without val loss improvement
- Requires CUDA GPU

### Step 3: Prediction & Volume (`predict_and_volume.py`)

```mermaid
flowchart LR
    A["CT Volume<br/>NIfTI"] --> B["Normalize<br/>(x-min)/(max-min)"]
    B --> C["Slice-by-Slice<br/>Pad to 16x → Infer"]
    C --> D["Softmax → Argmax<br/>Crop back"]
    D --> E["Remove Small<br/>Components <50 voxels"]
    E --> F["Save Predicted<br/>Mask NIfTI"]
    E --> G["Compute<br/>Voxel Volumes"]
    G --> H["tmj_volumes.csv<br/>tmj_volumes.json"]
```

- Loads trained model from `models/best_model.pth`
- Per-slice inference with padding to dimensions divisible by 16 (required by 4× downsampling in U-Net)
- Post-processing: removes connected components smaller than 50 voxels per class
- Computes volumes: `voxel_count × product(voxel_spacing)` → mm³ → cm³

### Step 4: STL Generation (`masks_to_stl.py`)

- Applies `skimage.measure.marching_cubes` (level=0.5) on binary masks
- Generates ASCII STL files with computed face normals
- Processes both ground truth (`actual`) and predicted (`pred`) masks

### Step 5: Visual Comparison (`compare_visual.py`)

For each patient and side (left/right), generates:

- **4-column panel** per selected slice: CT | Ground Truth Overlay | Predicted Overlay | Error Map
- **Error Map colors:** Green = True Positive, Red = False Positive, Blue = False Negative
- **Top-view MIP** (Maximum Intensity Projection) with combined overlay and error map

---

## Model Architecture

```mermaid
flowchart TD
    subgraph Encoder
        I["Input<br/>1×H×W"] --> DC1["DoubleConv 1→64"]
        DC1 --> M1["MaxPool 2×2"]
        M1 --> DC2["DoubleConv 64→128"]
        DC2 --> M2["MaxPool 2×2"]
        M2 --> DC3["DoubleConv 128→256"]
        DC3 --> M3["MaxPool 2×2"]
        M3 --> DC4["DoubleConv 256→512"]
        DC4 --> M4["MaxPool 2×2"]
        M4 --> B["DoubleConv 512→1024"]
    end

    subgraph Decoder
        B --> UP1["Up-Conv 1024→512"]
        DC4 --> AG1["Attention Gate"]
        UP1 --> CAT1["Concat"]
        AG1 --> CAT1
        CAT1 --> DC5["DoubleConv 1024→512"]

        DC5 --> UP2["Up-Conv 512→256"]
        DC3 --> AG2["Attention Gate"]
        UP2 --> CAT2["Concat"]
        AG2 --> CAT2
        CAT2 --> DC6["DoubleConv 512→256"]

        DC6 --> UP3["Up-Conv 256→128"]
        DC2 --> AG3["Attention Gate"]
        UP3 --> CAT3["Concat"]
        AG3 --> CAT3
        CAT3 --> DC7["DoubleConv 256→128"]

        DC7 --> UP4["Up-Conv 128→64"]
        DC1 --> AG4["Attention Gate"]
        UP4 --> CAT4["Concat"]
        AG4 --> CAT4
        CAT4 --> DC8["DoubleConv 128→64"]
    end

    DC8 --> OUT["Conv 1×1<br/>64→3 Channels"]
    OUT --> SOFT["Softmax → Argmax<br/>Background / Left / Right"]

    subgraph AttentionGate
        GATE_IN["Gating Signal<br/>(from decoder)"] --> WG["Conv 1×1 + BN"]
        SKIP_IN["Skip Connection<br/>(from encoder)"] --> WX["Conv 1×1 + BN"]
        WG --> SUM["ReLU +"]
        WX --> SUM
        SUM --> PSI["Conv 1×1 + BN + Sigmoid"]
        PSI --> MUL["× (element-wise)"]
        SKIP_IN --> MUL
        MUL --> GATE_OUT["Attended Features"]
    end
```

### Channel Progression

| Stage | Input Channels | Output Channels |
|-------|---------------|-----------------|
| Initial Conv | 1 | 64 |
| Down 1 | 64 | 128 |
| Down 2 | 128 | 256 |
| Down 3 | 256 | 512 |
| Down 4 (bottleneck) | 512 | 1024 |
| Up 1 | 1024 + 512 | 512 |
| Up 2 | 512 + 256 | 256 |
| Up 3 | 256 + 128 | 128 |
| Up 4 | 128 + 64 | 64 |
| Output | 64 | 3 |

Each `DoubleConv` block: `Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU`

---

## Results

### Volume Output (`results/tmj_volumes.csv`)

| Patient | Left (cm³) | Right (cm³) |
|---------|-----------|------------|
| Crish Shah | 1.52 | 0.66 |
| Habiba Agadhi | 1.06 | 1.39 |
| Meena Kolamkar | 1.44 | 1.14 |
| Omkar Parmar | 1.27 | 2.00 |
| Prathmesh Bagul | 1.54 | 2.24 |
| Samita Kembavi | 0.80 | 1.08 |
| Sanatkumar Khot | 2.50 | 1.42 |
| Vandana Gulati | 1.36 | 1.06 |

### Training Metrics

- **Model:** Attention U-Net 2D (31.4M parameters)
- **Best Val Loss:** 0.939
- **Test Dice:** Left = 0.601, Right = 0.788, Mean = 0.694

---

## File Formats

| Format | Usage | Reader/Writer |
|--------|-------|---------------|
| `.zip` | Patient data archives | `zipfile` |
| `.nrrd` | Raw CT + segmentation | `SimpleITK` |
| `.nii.gz` | Processed volumes + masks | `NiBabel` |
| `.pth` | PyTorch model weights | `torch.save/load` |
| `.stl` | 3D mesh (ASCII) | Custom parser (`masks_to_stl.py`) |
| `.csv` | Tabular volume results | `pandas` |
| `.json` | Training history + volume data | `json` |
| `.png` | Plots + comparison images | `matplotlib` |

---

## GUI Controls (STL 3D Viewer)

| Interaction | Action |
|-------------|--------|
| Left drag | Rotate |
| Scroll | Zoom |
| Right drag | Pan |
| Checkboxes | Toggle Actual / Predicted / Left / Right |
| Opacity slider | Blend between meshes |
| Reset View | Return to default camera position |

---

## License

Internal research project.
