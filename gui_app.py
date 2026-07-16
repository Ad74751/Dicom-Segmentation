import sys, os, subprocess, json, time
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QTabWidget, QTableWidget, QTableWidgetItem,
    QLabel, QComboBox, QSlider, QGroupBox, QGridLayout,
    QMessageBox, QHeaderView, QScrollArea, QCheckBox,
    QFrame, QProgressBar, QSpinBox, QStatusBar, QSplitter,
    QInputDialog, QLineEdit, QFileDialog,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QSize
from PyQt5.QtGui import QFont, QPixmap, QPalette, QColor

try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    import matplotlib
    matplotlib.use("Qt5Agg")
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import pyqtgraph.opengl as gl
    from pyqtgraph.opengl import GLViewWidget, GLMeshItem
    import pyqtgraph as pg
    HAS_GL = True
except ImportError:
    HAS_GL = False

BASE_DIR = Path(__file__).parent.resolve()
SCRIPTS = {
    "download": BASE_DIR / "download_data.py",
    "prepare": BASE_DIR / "prepare_data.py",
    "train": BASE_DIR / "train.py",
    "predict": BASE_DIR / "predict_and_volume.py",
    "stl": BASE_DIR / "masks_to_stl.py",
    "compare": BASE_DIR / "compare_visual.py",
}
if sys.platform == "win32":
    VENV_PYTHON = BASE_DIR / ".venv" / "Scripts" / "python.exe"
else:
    VENV_PYTHON = BASE_DIR / ".venv" / "bin" / "python"

PROCESSED = BASE_DIR / "data" / "processed"
RESULTS = BASE_DIR / "results"
MODELS = BASE_DIR / "models"
COMPARISON = BASE_DIR / "comparison"
STL_DIR = BASE_DIR / "stl_files"
CACHE_FILE = PROCESSED / ".cache.json"


class PipelineWorker(QThread):
    output = pyqtSignal(str)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, script_path, args=None):
        super().__init__()
        self.script_path = script_path
        self.args = args or []
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        cmd = [str(VENV_PYTHON), str(self.script_path)] + self.args
        self.output.emit(f">>> {' '.join(cmd)}\n")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            popen_kwargs = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 0,
                "cwd": str(BASE_DIR),
                "env": env
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            proc = subprocess.Popen(cmd, **popen_kwargs)

            for line in iter(proc.stdout.readline, ""):
                if self._cancelled:
                    proc.kill()
                    self.output.emit("\n!!! CANCELLED\n")
                    self.finished_signal.emit(False, "Cancelled")
                    return
                self.output.emit(line)
            proc.wait()
            ok = proc.returncode == 0
            msg = f"Exit code {proc.returncode}" if not ok else "Completed"
            self.finished_signal.emit(ok, msg)
        except Exception as e:
            self.output.emit(f"\n!!! ERROR: {e}\n")
            self.finished_signal.emit(False, str(e))


def load_volume_csv():
    csv_path = RESULTS / "tmj_volumes.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None

def load_raw_volume_csv():
    csv_path = PROCESSED / "tmj_volumes_raw.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None

def load_training_summary():
    path = MODELS / "training_summary.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

def get_patient_names():
    ct_files = sorted(PROCESSED.glob("*_ct.nii.gz"))
    return [f.name.replace("_ct.nii.gz", "") for f in ct_files]

def load_ct_and_mask(patient_name):
    ct_path = PROCESSED / f"{patient_name}_ct.nii.gz"
    mask_path = PROCESSED / f"{patient_name}_mask.nii.gz"
    pred_path = RESULTS / f"{patient_name}_pred_mask.nii.gz"
    ct = nib.load(str(ct_path)).get_fdata().astype(np.float32) if ct_path.exists() else None
    mask = nib.load(str(mask_path)).get_fdata().astype(np.uint8) if mask_path.exists() else None
    pred = nib.load(str(pred_path)).get_fdata().astype(np.uint8) if pred_path.exists() else None
    return ct, mask, pred

def parse_ascii_stl(path):
    vertices = []
    faces = []
    verts_in_face = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("vertex"):
                parts = s.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                verts_in_face.append(len(vertices) - 1)
                if len(verts_in_face) == 3:
                    faces.append(list(verts_in_face))
                    verts_in_face = []
    vertices = np.array(vertices, dtype=np.float32)
    faces = np.array(faces, dtype=np.int32)
    return vertices, faces


class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)


class PipelineTab(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        steps = [
            ("Download GDrive Data", "download", False),
            ("Prepare Data", "prepare", False),
            ("Train Model", "train", True),
            ("Predict & Volume", "predict", False),
            ("Generate STL", "stl", False),
            ("Compare Visual", "compare", False),
        ]

        btn_layout = QGridLayout()
        self.step_buttons = {}
        for i, (label, key, has_epochs) in enumerate(steps):
            row, col = divmod(i, 6)
            btn = QPushButton(label)
            btn.setMinimumHeight(40)
            if key == "download":
                btn.setStyleSheet("font-weight: bold; font-size: 12px; background-color: #2196F3; color: white;")
            else:
                btn.setStyleSheet("font-weight: bold; font-size: 12px;")
            btn.clicked.connect(lambda checked, k=key, h=has_epochs: self.run_step(k, h))
            self.step_buttons[key] = btn
            btn_layout.addWidget(btn, row * 2, col)


            if has_epochs:
                sb = QSpinBox()
                sb.setRange(1, 200)
                sb.setValue(10)
                sb.setPrefix("epochs: ")
                sb.setMinimumHeight(24)
                self.epoch_spin = sb
                btn_layout.addWidget(sb, row * 2 + 1, col, Qt.AlignCenter)

        run_all_btn = QPushButton("Run Full Pipeline (All Steps)")
        run_all_btn.setMinimumHeight(44)
        run_all_btn.setStyleSheet("font-weight: bold; font-size: 14px; background-color: #4CAF50; color: white;")
        run_all_btn.clicked.connect(self.run_all)
        self.run_all_btn = run_all_btn

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setMinimumHeight(36)
        self.cancel_btn.setStyleSheet("font-weight: bold; background-color: #f44336; color: white;")
        self.cancel_btn.clicked.connect(self.cancel_step)
        self.cancel_btn.setEnabled(False)

        self.progress = QProgressBar()
        self.progress.setVisible(False)

        top_row = QHBoxLayout()
        top_row.addWidget(run_all_btn)
        top_row.addWidget(self.cancel_btn)
        top_row.addWidget(self.progress)

        layout.addLayout(btn_layout)
        layout.addLayout(top_row)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4;")
        layout.addWidget(QLabel("Output Log:"))
        layout.addWidget(self.log)

        self._log_buffer = []
        self._log_timer = QTimer()
        self._log_timer.setInterval(50)
        self._log_timer.timeout.connect(self._flush_log)
        self._log_timer.start()

    def _flush_log(self):
        if not self._log_buffer:
            return
        text = "".join(self._log_buffer)
        self._log_buffer.clear()
        self.log.moveCursor(self.log.textCursor().End)
        self.log.insertPlainText(text)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def log_msg(self, msg):
        self._log_buffer.append(msg)

    def run_step(self, key, has_epochs=False):
        if key == "prepare":
            raw_data_dir = BASE_DIR / "raw_data"
            has_patients = False
            if raw_data_dir.exists():
                has_patients = (
                    any(d.is_dir() and not d.name.startswith(".") and not d.name.startswith("_") for d in raw_data_dir.iterdir()) or
                    any(f.suffix.lower() == ".zip" for f in raw_data_dir.iterdir())
                )
            if not has_patients:
                has_patients = (
                    any(BASE_DIR.glob("*left.zip")) or
                    any(BASE_DIR.glob("*right.zip")) or
                    any(BASE_DIR.glob("*.zip"))
                )
            if not has_patients:
                QMessageBox.warning(self, "No Patient Data", "No patient files or folders found in raw_data or project directory.")
                return

        args = []
        if key == "download":
            url, ok = QInputDialog.getText(
                self, "GDrive Download",
                "Enter Google Drive public folder or file URL:",
                QLineEdit.Normal, ""
            )
            if not ok or not url.strip():
                return
            args.append(url.strip())

        self.log_msg(f"\n{'='*60}\n")
        self.log_msg(f"Starting step: {key}\n")
        self.log_msg(f"{'='*60}\n")

        if has_epochs and hasattr(self, 'epoch_spin'):
            args.append(str(self.epoch_spin.value()))
        if key == "train" and "--force" in sys.argv:
            args.append("--force")

        self.set_buttons_enabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.progress.setValue(0)

        script = SCRIPTS[key]
        self.worker = PipelineWorker(script, args)
        self.worker.output.connect(self.log_msg)
        self.worker.finished_signal.connect(self.on_step_finished)
        self.worker.start()

    def run_all(self):
        self.steps_queue = ["prepare", "train", "predict", "stl", "compare"]
        self.run_next_queued()

    def run_next_queued(self):
        if not hasattr(self, 'steps_queue') or not self.steps_queue:
            return
        key = self.steps_queue.pop(0)
        self._post_step_target = key
        self.run_step(key, key == "train")

    def on_step_finished(self, ok, msg):
        self.set_buttons_enabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setVisible(False)

        if ok:
            self.log_msg(f"\n>>> Step completed successfully.\n")
            if hasattr(self, '_post_step_target') and self._post_step_target:
                QTimer.singleShot(500, self.run_next_queued)
        else:
            self.log_msg(f"\n>>> Step FAILED: {msg}\n")
            self.steps_queue = []

    def cancel_step(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.steps_queue = []

    def set_buttons_enabled(self, enabled):
        for btn in self.step_buttons.values():
            btn.setEnabled(enabled)
        self.run_all_btn.setEnabled(enabled)


class VolumeChartTab(QWidget):
    def __init__(self):
        super().__init__()
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        if not HAS_MPL:
            layout.addWidget(QLabel("Matplotlib not installed. Install it for charts."))
            return

        self.canvas = MplCanvas(self, width=10, height=5)
        layout.addWidget(self.canvas)

        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(QLabel("Volume Results (Predicted):"))
        layout.addWidget(self.table)

        self.refresh_btn = QPushButton("Refresh Data")
        self.refresh_btn.clicked.connect(self.refresh)
        layout.addWidget(self.refresh_btn)
        self.refresh()

    def refresh(self):
        self.table.setRowCount(0)
        df_pred = load_volume_csv()
        if df_pred is None:
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No volume results found.\nRun Predict & Volume step first.",
                    ha='center', va='center', transform=ax.transAxes, fontsize=14)
            self.canvas.draw()
            return

        cols = ["patient", "left_vol_cm3", "right_vol_cm3"]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(["Patient", "Left TMJ (cm3)", "Right TMJ (cm3)"])
        self.table.setRowCount(len(df_pred))
        for i, row in df_pred.iterrows():
            for j, col in enumerate(cols):
                val = row[col]
                item = QTableWidgetItem(str(val) if not isinstance(val, str) else val)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        df_raw = load_raw_volume_csv()
        has_raw = df_raw is not None and len(df_raw) > 0

        self.canvas.fig.clear()
        ax1 = self.canvas.fig.add_subplot(121)
        ax2 = self.canvas.fig.add_subplot(122)

        names = df_pred["patient"].tolist()
        x = np.arange(len(names))
        w = 0.35

        if has_raw:
            raw_map = {r["patient"]: r for _, r in df_raw.iterrows()}
            gt_left = [raw_map.get(n, {}).get("left_vol_cm3", 0) for n in names]
            gt_right = [raw_map.get(n, {}).get("right_vol_cm3", 0) for n in names]
            ax1.bar(x - w/2, gt_left, w, label="Ground Truth", color="#66b3ff", alpha=0.85)
            ax1.bar(x + w/2, df_pred["left_vol_cm3"], w, label="Predicted", color="#ff9999", alpha=0.85)
            ax1.set_title("Left TMJ Volume (cm3)")
            ax1.legend()

            ax2.bar(x - w/2, gt_right, w, label="Ground Truth", color="#66b3ff", alpha=0.85)
            ax2.bar(x + w/2, df_pred["right_vol_cm3"], w, label="Predicted", color="#ff9999", alpha=0.85)
            ax2.set_title("Right TMJ Volume (cm3)")
            ax2.legend()
        else:
            ax1.bar(x, df_pred["left_vol_cm3"], color="#ff9999", alpha=0.85)
            ax1.set_title("Left TMJ Volume (cm3)")
            ax2.bar(x, df_pred["right_vol_cm3"], color="#66b3ff", alpha=0.85)
            ax2.set_title("Right TMJ Volume (cm3)")

        for ax in [ax1, ax2]:
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Volume (cm3)")
            ax.grid(axis="y", alpha=0.3)

        self.canvas.fig.tight_layout()
        self.canvas.draw()


class TrainingCurvesTab(QWidget):
    def __init__(self):
        super().__init__()
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        if not HAS_MPL:
            layout.addWidget(QLabel("Matplotlib not installed."))
            return

        self.canvas = MplCanvas(self, width=10, height=6)
        layout.addWidget(self.canvas)

        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh)
        layout.addWidget(self.refresh_btn)
        self.refresh()

    def refresh(self):
        summary = load_training_summary()
        self.canvas.fig.clear()

        if summary is None:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No training data found.\nRun the Train step first.",
                    ha='center', va='center', transform=ax.transAxes, fontsize=14)
            self.info_label.setText("")
            self.canvas.draw()
            return

        epochs = range(1, summary["epochs_completed"] + 1)

        ax1 = self.canvas.fig.add_subplot(121)
        ax1.plot(epochs, summary["train_loss"], "o-", label="Train Loss", color="#2196F3")
        ax1.plot(epochs, summary["val_loss"], "s-", label="Val Loss", color="#FF5722")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training & Validation Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = self.canvas.fig.add_subplot(122)
        ax2.plot(epochs, summary["val_dice_left"], "o-", label="Left TMJ", color="#4CAF50")
        ax2.plot(epochs, summary["val_dice_right"], "s-", label="Right TMJ", color="#2196F3")
        ax2.plot(epochs, summary["val_dice_mean"], "^-", label="Mean", color="#FF9800")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Dice Score")
        ax2.set_title("Validation Dice Scores")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        info = (
            f"<b>Model:</b> {summary.get('model', 'N/A')} &nbsp;|&nbsp; "
            f"<b>Parameters:</b> {summary.get('total_params', 0):,} &nbsp;|&nbsp; "
            f"<b>Device:</b> {summary.get('device', 'N/A')} &nbsp;|&nbsp; "
            f"<b>GPU:</b> {summary.get('gpu_name', 'N/A')} &nbsp;|&nbsp; "
            f"<b>Epochs:</b> {summary.get('epochs_completed', 0)} &nbsp;|&nbsp; "
            f"<b>Train Time:</b> {summary.get('total_train_time_min', 0)} min<br>"
            f"<b>Test Dice:</b> Left={summary.get('test_dice_left', 'N/A'):.3f}, "
            f"Right={summary.get('test_dice_right', 'N/A'):.3f}, "
            f"Mean={summary.get('test_dice_mean', 'N/A'):.3f} &nbsp;|&nbsp; "
            f"<b>Best Val Loss:</b> {summary.get('best_val_loss', 'N/A'):.4f} &nbsp;|&nbsp; "
            f"<b>Batch:</b> {summary.get('batch_size', 'N/A')}"
        )
        self.info_label.setText(info)
        self.canvas.fig.tight_layout()
        self.canvas.draw()


class ComparisonViewerTab(QWidget):
    def __init__(self):
        super().__init__()
        self.images = []
        self.current_idx = 0
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        controls_widget = QWidget()
        controls = QHBoxLayout(controls_widget)
        self.prev_btn = QPushButton("< Previous")
        self.prev_btn.clicked.connect(self.prev_image)
        self.next_btn = QPushButton("Next >")
        self.next_btn.clicked.connect(self.next_image)
        self.img_label_control = QLabel("No images")
        self.img_label_control.setAlignment(Qt.AlignCenter)
        controls.addWidget(self.prev_btn)
        controls.addWidget(self.img_label_control)
        controls.addWidget(self.next_btn)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.image_label = QLabel("No comparison images found.\nRun Compare Visual step first.")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setScaledContents(False)
        self.scroll.setWidget(self.image_label)

        layout.addWidget(controls_widget)
        layout.addWidget(self.scroll)

        self.refresh_btn = QPushButton("Refresh Image List")
        self.refresh_btn.clicked.connect(self.refresh)
        layout.addWidget(self.refresh_btn)
        self.refresh()

    def refresh(self):
        if COMPARISON.exists():
            self.images = sorted(COMPARISON.glob("*.png"))
        else:
            self.images = []
        self.current_idx = 0
        self.show_image()

    def show_image(self):
        if not self.images:
            self.image_label.setText("No comparison images found.\nRun Compare Visual step first.")
            self.img_label_control.setText("0 / 0")
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            return

        self.prev_btn.setEnabled(self.current_idx > 0)
        self.next_btn.setEnabled(self.current_idx < len(self.images) - 1)

        path = self.images[self.current_idx]
        self.img_label_control.setText(f"{self.current_idx + 1} / {len(self.images)}  -  {path.name}")
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.image_label.setText(f"Could not load {path.name}")
            return

        max_w = self.scroll.viewport().width() - 20
        max_h = self.scroll.viewport().height() - 20
        pixmap = pixmap.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(pixmap)

    def prev_image(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.show_image()

    def next_image(self):
        if self.current_idx < len(self.images) - 1:
            self.current_idx += 1
            self.show_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_image()


class SliceViewerTab(QWidget):
    def __init__(self):
        super().__init__()
        self.ct_data = None
        self.mask_data = None
        self.pred_data = None
        self.current_z = 0
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel("Patient:"))
        self.patient_combo = QComboBox()
        self.patient_combo.currentTextChanged.connect(self.load_patient)
        top.addWidget(self.patient_combo)

        self.show_truth = QCheckBox("Ground Truth")
        self.show_truth.setChecked(True)
        self.show_pred = QCheckBox("Prediction")
        self.show_pred.setChecked(True)
        top.addWidget(self.show_truth)
        top.addWidget(self.show_pred)
        self.show_truth.stateChanged.connect(self.update_view)
        self.show_pred.stateChanged.connect(self.update_view)

        top.addStretch()
        self.info_label = QLabel()
        top.addWidget(self.info_label)
        layout.addLayout(top)

        if not HAS_MPL:
            layout.addWidget(QLabel("Matplotlib not installed."))
            return

        self.canvas = MplCanvas(self, width=8, height=6)
        layout.addWidget(self.canvas)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(QLabel("Slice:"))
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.valueChanged.connect(self.on_slider_change)
        slider_layout.addWidget(self.slice_slider)
        self.slice_spin = QSpinBox()
        self.slice_spin.valueChanged.connect(self.on_spin_change)
        slider_layout.addWidget(self.slice_spin)
        layout.addLayout(slider_layout)

        self.populate_patients()

    def refresh(self):
        self.populate_patients()

    def populate_patients(self):
        self.patient_combo.blockSignals(True)
        self.patient_combo.clear()
        names = get_patient_names()
        if names:
            self.patient_combo.addItems(names)
        self.patient_combo.blockSignals(False)
        if names:
            self.load_patient(names[0])

    def load_patient(self, name):
        if not name:
            return
        ct, mask, pred = load_ct_and_mask(name)
        self.ct_data = ct
        self.mask_data = mask
        self.pred_data = pred

        if ct is not None:
            d = ct.shape[-1]
            self.slice_slider.setRange(0, d - 1)
            self.slice_spin.setRange(0, d - 1)
            self.current_z = d // 2
            self.slice_slider.setValue(self.current_z)
            self.slice_spin.setValue(self.current_z)
            self.info_label.setText(f"Shape: {ct.shape[0]}x{ct.shape[1]}x{d}")
        self.update_view()

    def on_slider_change(self, val):
        self.current_z = val
        self.slice_spin.blockSignals(True)
        self.slice_spin.setValue(val)
        self.slice_spin.blockSignals(False)
        self.update_view()

    def on_spin_change(self, val):
        self.current_z = val
        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(val)
        self.slice_slider.blockSignals(False)
        self.update_view()

    def update_view(self):
        if not HAS_MPL:
            return

        self.canvas.fig.clear()

        if self.ct_data is None:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data loaded", ha='center', va='center', transform=ax.transAxes)
            self.canvas.draw()
            return

        z = self.current_z
        ct_slice = self.ct_data[:, :, z]
        ct_min, ct_max = ct_slice.min(), ct_slice.max()
        if ct_max > ct_min:
            ct_slice_norm = (ct_slice - ct_min) / (ct_max - ct_min)
        else:
            ct_slice_norm = ct_slice

        show_truth = self.show_truth.isChecked() and self.mask_data is not None
        show_pred = self.show_pred.isChecked() and self.pred_data is not None

        n_cols = 2 if (show_truth or show_pred) else 1
        has_both = show_truth and show_pred
        if has_both:
            n_cols = 3

        col = 0
        ax_ct = self.canvas.fig.add_subplot(1, n_cols, 1)
        ax_ct.imshow(ct_slice_norm, cmap="gray")
        ax_ct.set_title(f"CT Slice z={z}")
        ax_ct.axis("off")
        col += 1

        if show_truth:
            ax = self.canvas.fig.add_subplot(1, n_cols, col + 1)
            mask_slice = self.mask_data[:, :, z]
            overlay = np.stack([ct_slice_norm] * 3, axis=-1)
            overlay[mask_slice == 1] = [1, 0.27, 0.27]
            overlay[mask_slice == 2] = [0.27, 0.27, 1]
            ax.imshow(overlay)
            ax.set_title("Ground Truth (L=red, R=blue)")
            ax.axis("off")
            col += 1

        if show_pred:
            ax = self.canvas.fig.add_subplot(1, n_cols, col + 1)
            pred_slice = self.pred_data[:, :, z]
            overlay = np.stack([ct_slice_norm] * 3, axis=-1)
            overlay[pred_slice == 1] = [1, 0.27, 0.27]
            overlay[pred_slice == 2] = [0.27, 0.27, 1]
            ax.imshow(overlay)
            ax.set_title("Prediction (L=red, R=blue)")
            ax.axis("off")

        self.canvas.fig.tight_layout()
        self.canvas.draw()


class STLFilesTab(QWidget):
    def __init__(self):
        super().__init__()
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        self.refresh_btn = QPushButton("Refresh STL File List")
        self.refresh_btn.clicked.connect(self.refresh)
        layout.addWidget(self.refresh_btn)

        self.list_widget = QTextEdit()
        self.list_widget.setReadOnly(True)
        self.list_widget.setFont(QFont("Consolas", 9))
        layout.addWidget(QLabel("Generated STL Files:"))
        layout.addWidget(self.list_widget)

        self.refresh()

    def refresh(self):
        if not STL_DIR.exists():
            self.list_widget.setText("No stl_files directory found.")
            return

        stl_files = sorted(STL_DIR.glob("*.stl"))
        if not stl_files:
            self.list_widget.setText("No STL files found.\nRun Generate STL step first.")
            return

        lines = []
        for f in stl_files:
            size_kb = f.stat().st_size / 1024
            lines.append(f"{f.name:<55s} {size_kb:>8.1f} KB")
        self.list_widget.setText("\n".join(lines))


class STL3DViewerTab(QWidget):
    COLOR_ACTUAL_LEFT = (1.0, 0.3, 0.3, 0.85)
    COLOR_ACTUAL_RIGHT = (0.3, 0.3, 1.0, 0.85)
    COLOR_PRED_LEFT = (1.0, 0.7, 0.0, 0.7)
    COLOR_PRED_RIGHT = (0.0, 0.85, 1.0, 0.7)

    def __init__(self):
        super().__init__()
        self.mesh_items = []
        self.loaded_data = {}
        self.setup_ui()

    def setup_ui(self):
        splitter = QSplitter(Qt.Horizontal)
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().addWidget(splitter)

        left_panel = QWidget()
        left = QVBoxLayout(left_panel)
        left.setSpacing(8)
        left.setContentsMargins(10, 10, 10, 10)

        left.addWidget(QLabel("<b>Patient</b>"))
        self.patient_combo = QComboBox()
        self.patient_combo.currentTextChanged.connect(self.on_change)
        left.addWidget(self.patient_combo)

        left.addSpacing(8)
        left.addWidget(QLabel("<b>Show / Hide</b>"))
        self.show_actual = QCheckBox("Actual (Ground Truth)")
        self.show_actual.setChecked(True)
        self.show_actual.toggled.connect(self.on_change)
        left.addWidget(self.show_actual)
        self.show_pred = QCheckBox("Predicted")
        self.show_pred.setChecked(True)
        self.show_pred.toggled.connect(self.on_change)
        left.addWidget(self.show_pred)
        self.show_left = QCheckBox("Left TMJ")
        self.show_left.setChecked(True)
        self.show_left.toggled.connect(self.on_change)
        left.addWidget(self.show_left)
        self.show_right = QCheckBox("Right TMJ")
        self.show_right.setChecked(True)
        self.show_right.toggled.connect(self.on_change)
        left.addWidget(self.show_right)

        left.addSpacing(8)
        left.addWidget(QLabel("<b>Opacity</b>"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(10, 100)
        self.opacity_slider.setValue(70)
        self.opacity_slider.valueChanged.connect(self.on_change)
        left.addWidget(self.opacity_slider)
        self.opacity_label = QLabel("70%")
        self.opacity_label.setAlignment(Qt.AlignCenter)
        self.opacity_slider.valueChanged.connect(
            lambda v: self.opacity_label.setText(f"{v}%"))
        left.addWidget(self.opacity_label)

        left.addSpacing(8)
        reset_btn = QPushButton("Reset View")
        reset_btn.clicked.connect(self.reset_view)
        reset_btn.setMinimumHeight(32)
        left.addWidget(reset_btn)

        left.addStretch()

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #666;")
        left.addWidget(self.status_label)

        splitter.addWidget(left_panel)

        if not HAS_GL:
            no_gl = QLabel("pyqtgraph.opengl not available.\nInstall: uv pip install pyqtgraph PyOpenGL")
            no_gl.setAlignment(Qt.AlignCenter)
            splitter.addWidget(no_gl)
            splitter.setSizes([200, 600])
            return

        self.gl_view = GLViewWidget()
        self.gl_view.setBackgroundColor(QColor(30, 30, 30))
        splitter.addWidget(self.gl_view)

        self.grid = gl.GLGridItem()
        self.grid.setSize(200, 200)
        self.grid.setSpacing(10, 10)
        self.gl_view.addItem(self.grid)

        splitter.setSizes([250, 750])
        self.populate_patients()

    def refresh(self):
        current = self.patient_combo.currentText()
        self.populate_patients()
        if current and current != self.patient_combo.currentText():
            idx = self.patient_combo.findText(current)
            if idx >= 0:
                self.patient_combo.setCurrentIndex(idx)
        elif current:
            self.load_patient(current)

    def populate_patients(self):
        self.patient_combo.blockSignals(True)
        self.patient_combo.clear()
        names = []
        if STL_DIR.exists():
            stl_files = sorted(STL_DIR.glob("*.stl"))
            seen = set()
            for f in stl_files:
                parts = f.stem.rsplit("_", 2)
                if len(parts) == 3:
                    seen.add(parts[0])
            names = sorted(seen)
        if names:
            self.patient_combo.addItems(names)
        else:
            self.patient_combo.addItem("(No STL files)")
        self.patient_combo.blockSignals(False)
        if names:
            self.load_patient(names[0])

    def load_patient(self, name):
        for item in self.mesh_items:
            self.gl_view.removeItem(item)
        self.mesh_items.clear()
        self.loaded_data.clear()

        if not name or name.startswith("(No"):
            self.status_label.setText("No STL files available.")
            return

        self.stl_files = {
            "actual_left": STL_DIR / f"{name}_actual_left.stl",
            "actual_right": STL_DIR / f"{name}_actual_right.stl",
            "pred_left": STL_DIR / f"{name}_pred_left.stl",
            "pred_right": STL_DIR / f"{name}_pred_right.stl",
        }
        self.current_patient = name
        self.parse_all_meshes()

    def parse_all_meshes(self):
        for key in ["actual_left", "actual_right", "pred_left", "pred_right"]:
            path = self.stl_files[key]
            if path.exists():
                try:
                    verts, faces = parse_ascii_stl(path)
                    self.loaded_data[key] = (verts, faces)
                except Exception:
                    self.loaded_data[key] = None
            else:
                self.loaded_data[key] = None
        self.update_view()

    def compute_global_center(self, active_keys):
        all_verts = []
        for key in active_keys:
            data = self.loaded_data.get(key)
            if data is not None:
                all_verts.append(data[0])
        if not all_verts:
            return np.zeros(3)
        return np.vstack(all_verts).mean(axis=0)

    def get_mesh_item(self, verts, faces, color):
        mesh = gl.MeshData(vertexes=verts, faces=faces)
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        nlen = np.linalg.norm(fn, axis=1, keepdims=True)
        nlen[nlen == 0] = 1
        fn /= nlen
        normals = np.zeros_like(verts)
        np.add.at(normals, faces[:, 0], fn)
        np.add.at(normals, faces[:, 1], fn)
        np.add.at(normals, faces[:, 2], fn)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        nlen[nlen == 0] = 1
        mesh.vertexNormals = normals / nlen
        item = GLMeshItem(meshdata=mesh, color=color, shader="smooth",
                          smooth=False, drawEdges=False, glOptions="translucent")
        return item

    def update_view(self):
        for item in self.mesh_items:
            self.gl_view.removeItem(item)
        self.mesh_items.clear()

        if not hasattr(self, 'stl_files') or not self.loaded_data:
            return

        alpha = self.opacity_slider.value() / 100.0
        show_actual = self.show_actual.isChecked()
        show_pred = self.show_pred.isChecked()
        show_left = self.show_left.isChecked()
        show_right = self.show_right.isChecked()

        active_keys = []
        configs = []
        if show_actual and show_left:
            active_keys.append("actual_left")
            configs.append(("actual_left", self.COLOR_ACTUAL_LEFT, "Actual Left"))
        if show_actual and show_right:
            active_keys.append("actual_right")
            configs.append(("actual_right", self.COLOR_ACTUAL_RIGHT, "Actual Right"))
        if show_pred and show_left:
            active_keys.append("pred_left")
            configs.append(("pred_left", self.COLOR_PRED_LEFT, "Pred Left"))
        if show_pred and show_right:
            active_keys.append("pred_right")
            configs.append(("pred_right", self.COLOR_PRED_RIGHT, "Pred Right"))

        global_center = self.compute_global_center(active_keys)

        for key, base_color, label in configs:
            data = self.loaded_data.get(key)
            if data is None:
                continue
            verts, faces = data
            verts_centered = verts - global_center
            color = base_color[:3] + (alpha,)
            item = self.get_mesh_item(verts_centered, faces, color)
            self.gl_view.addItem(item)
            self.mesh_items.append(item)

        status = []
        for key in ["actual_left", "actual_right", "pred_left", "pred_right"]:
            data = self.loaded_data.get(key)
            exists = data is not None
            label = key.replace("_", " ").title()
            status.append(f"{label}: {'YES' if exists else '--'}")
        self.status_label.setText("Status:  " + "  |  ".join(status))

    def on_change(self):
        self.update_view()

    def reset_view(self):
        self.gl_view.setCameraPosition(distance=200)
        self.gl_view.orbit(0, 0)


def get_gpu_status_text():
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            name = torch.cuda.get_device_name(device)
            total_mem = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            return f"GPU: {name} ({total_mem:.2f} GB)"
        else:
            return "GPU: CPU Mode (No CUDA)"
    except ImportError:
        return "GPU: PyTorch not installed"
    except Exception as e:
        return f"GPU: Error ({e})"


class InferenceTab(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.ct_data = None
        self.pred_data = None
        self.current_z = 0
        self.setup_ui()

    def setup_ui(self):
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        # Left Panel (Settings and Log)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        inputs_group = QGroupBox("Inference Settings")
        grid = QGridLayout(inputs_group)

        grid.addWidget(QLabel("Input CT Scan:"), 0, 0)
        self.ct_path_edit = QLineEdit()
        self.ct_path_edit.setPlaceholderText("Select a .nrrd or .nii.gz CT volume...")
        self.ct_path_edit.setReadOnly(True)
        grid.addWidget(self.ct_path_edit, 0, 1)
        ct_browse_btn = QPushButton("Browse...")
        ct_browse_btn.clicked.connect(self.browse_ct)
        grid.addWidget(ct_browse_btn, 0, 2)

        grid.addWidget(QLabel("Trained Model (.pth):"), 1, 0)
        self.model_path_edit = QLineEdit()
        default_model = BASE_DIR / "models" / "best_model.pth"
        if default_model.exists():
            self.model_path_edit.setText(str(default_model))
        else:
            self.model_path_edit.setPlaceholderText("Select PyTorch checkpoint file...")
        self.model_path_edit.setReadOnly(True)
        grid.addWidget(self.model_path_edit, 1, 1)
        model_browse_btn = QPushButton("Browse...")
        model_browse_btn.clicked.connect(self.browse_model)
        grid.addWidget(model_browse_btn, 1, 2)

        grid.addWidget(QLabel("Save Output Mask To:"), 2, 0)
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setPlaceholderText("Select location to save output mask...")
        self.output_path_edit.setReadOnly(True)
        grid.addWidget(self.output_path_edit, 2, 1)
        output_browse_btn = QPushButton("Browse...")
        output_browse_btn.clicked.connect(self.browse_output)
        grid.addWidget(output_browse_btn, 2, 2)

        left_layout.addWidget(inputs_group)

        action_layout = QHBoxLayout()
        self.run_btn = QPushButton("Run Inference")
        self.run_btn.setMinimumHeight(40)
        self.run_btn.setStyleSheet("font-weight: bold; background-color: #4CAF50; color: white;")
        self.run_btn.clicked.connect(self.run_inference)
        action_layout.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.setStyleSheet("font-weight: bold; background-color: #f44336; color: white;")
        self.cancel_btn.clicked.connect(self.cancel_inference)
        self.cancel_btn.setEnabled(False)
        action_layout.addWidget(self.cancel_btn)

        left_layout.addLayout(action_layout)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        left_layout.addWidget(self.progress)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4;")
        left_layout.addWidget(QLabel("Inference Log Output:"))
        left_layout.addWidget(self.log)

        # Right Panel (Visual Preview)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        preview_header = QHBoxLayout()
        preview_header.addWidget(QLabel("<b>Visual Preview</b>"))
        preview_header.addStretch()
        self.show_overlay_cb = QCheckBox("Show Predicted Overlay")
        self.show_overlay_cb.setChecked(True)
        self.show_overlay_cb.stateChanged.connect(self.update_preview_view)
        preview_header.addWidget(self.show_overlay_cb)
        right_layout.addLayout(preview_header)

        if HAS_MPL:
            self.canvas = MplCanvas(self, width=6, height=5)
            right_layout.addWidget(self.canvas)
        else:
            right_layout.addWidget(QLabel("Matplotlib not installed. Preview disabled."))

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(QLabel("Slice:"))
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setEnabled(False)
        self.slice_slider.valueChanged.connect(self.on_slider_change)
        slider_layout.addWidget(self.slice_slider)
        
        self.slice_spin = QSpinBox()
        self.slice_spin.setEnabled(False)
        self.slice_spin.valueChanged.connect(self.on_spin_change)
        slider_layout.addWidget(self.slice_spin)
        right_layout.addLayout(slider_layout)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([500, 700])
        
        layout.addWidget(splitter)

        self._log_buffer = []
        self._log_timer = QTimer()
        self._log_timer.setInterval(50)
        self._log_timer.timeout.connect(self._flush_log)
        self._log_timer.start()

        # Initial preview display
        self.update_preview_view()

    def browse_ct(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select CT Scan Volume", "",
            "Medical Images (*.nrrd *.nii.gz *.nii)"
        )
        if file_path:
            self.ct_path_edit.setText(file_path)
            ct_p = Path(file_path)
            suggested_out = BASE_DIR / "results" / f"{ct_p.stem}_pred_mask.nii.gz"
            self.output_path_edit.setText(str(suggested_out))
            self.load_preview_data()

    def browse_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Model Checkpoint", str(BASE_DIR / "models"),
            "PyTorch Weights (*.pth)"
        )
        if file_path:
            self.model_path_edit.setText(file_path)

    def browse_output(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Predicted Mask As", str(BASE_DIR / "results"),
            "NIfTI Image (*.nii.gz)"
        )
        if file_path:
            self.output_path_edit.setText(file_path)

    def _flush_log(self):
        if not self._log_buffer:
            return
        text = "".join(self._log_buffer)
        self._log_buffer.clear()
        self.log.moveCursor(self.log.textCursor().End)
        self.log.insertPlainText(text)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def log_msg(self, msg):
        self._log_buffer.append(msg)

    def load_preview_data(self):
        ct_path = self.ct_path_edit.text().strip()
        output_path = self.output_path_edit.text().strip()
        
        ct = None
        if ct_path and Path(ct_path).exists():
            try:
                if ct_path.lower().endswith(".nrrd"):
                    import SimpleITK as sitk
                    img = sitk.ReadImage(ct_path)
                    arr = sitk.GetArrayFromImage(img)
                    ct = arr.transpose(2, 1, 0)
                else:
                    ct = nib.load(ct_path).get_fdata().astype(np.float32)
            except Exception as e:
                self.log_msg(f"Preview warning: Failed to load CT image for preview: {e}\n")
                
        pred = None
        if output_path and Path(output_path).exists():
            try:
                pred = nib.load(output_path).get_fdata().astype(np.uint8)
            except Exception as e:
                pass
                
        self.ct_data = ct
        self.pred_data = pred
        
        if ct is not None:
            d = ct.shape[-1]
            self.slice_slider.setRange(0, d - 1)
            self.slice_spin.setRange(0, d - 1)
            self.current_z = d // 2
            self.slice_slider.setValue(self.current_z)
            self.slice_spin.setValue(self.current_z)
            self.slice_slider.setEnabled(True)
            self.slice_spin.setEnabled(True)
        else:
            self.slice_slider.setEnabled(False)
            self.slice_spin.setEnabled(False)
            
        self.update_preview_view()

    def on_slider_change(self, val):
        self.current_z = val
        self.slice_spin.blockSignals(True)
        self.slice_spin.setValue(val)
        self.slice_spin.blockSignals(False)
        self.update_preview_view()

    def on_spin_change(self, val):
        self.current_z = val
        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(val)
        self.slice_slider.blockSignals(False)
        self.update_preview_view()

    def update_preview_view(self):
        if not HAS_MPL:
            return
            
        self.canvas.fig.clear()
        
        if self.ct_data is None:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No preview data loaded.\nBrowse CT and run inference.", ha='center', va='center', transform=ax.transAxes)
            ax.axis("off")
            self.canvas.draw()
            return
            
        z = self.current_z
        ct_slice = self.ct_data[:, :, z]
        ct_min, ct_max = ct_slice.min(), ct_slice.max()
        if ct_max > ct_min:
            ct_slice_norm = (ct_slice - ct_min) / (ct_max - ct_min)
        else:
            ct_slice_norm = ct_slice
            
        ax = self.canvas.fig.add_subplot(111)
        ax.imshow(ct_slice_norm, cmap="gray")
        
        if self.pred_data is not None and self.show_overlay_cb.isChecked():
            pred_slice = self.pred_data[:, :, z]
            overlay = np.zeros((*pred_slice.shape, 4))
            # Left TMJ (label 1) -> Red
            overlay[pred_slice == 1] = [1.0, 0.27, 0.27, 0.4]
            # Right TMJ (label 2) -> Blue
            overlay[pred_slice == 2] = [0.27, 0.27, 1.0, 0.4]
            ax.imshow(overlay)
            
        ax.set_title(f"Inference Preview - Slice z={z}")
        ax.axis("off")
        self.canvas.draw()

    def run_inference(self):
        ct_path = self.ct_path_edit.text().strip()
        model_path = self.model_path_edit.text().strip()
        output_path = self.output_path_edit.text().strip()

        if not ct_path:
            QMessageBox.warning(self, "Input Required", "Please select an input CT scan volume.")
            return
        if not model_path:
            QMessageBox.warning(self, "Input Required", "Please select a trained model checkpoint.")
            return
        if not output_path:
            QMessageBox.warning(self, "Input Required", "Please select an output save path.")
            return

        self.log.clear()
        self.log_msg(f"Starting single volume inference...\n")
        
        args = [
            "--ct", ct_path,
            "--model", model_path,
            "--output", output_path
        ]

        self.set_controls_enabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)

        script = BASE_DIR / "run_single_inference.py"
        self.worker = PipelineWorker(script, args)
        self.worker.output.connect(self.log_msg)
        self.worker.finished_signal.connect(self.on_inference_finished)
        self.worker.start()

    def cancel_inference(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()

    def on_inference_finished(self, ok, msg):
        self.set_controls_enabled(True)
        self.progress.setVisible(False)
        if ok:
            self.load_preview_data()
            QMessageBox.information(
                self, "Inference Completed",
                f"Inference completed successfully!\nOutput saved to:\n{self.output_path_edit.text()}"
            )
        else:
            QMessageBox.critical(
                self, "Inference Failed",
                f"Inference failed:\n{msg}"
            )

    def set_controls_enabled(self, enabled):
        self.run_btn.setEnabled(enabled)
        self.cancel_btn.setEnabled(not enabled)
        for btn in self.findChildren(QPushButton):
            if btn != self.run_btn and btn != self.cancel_btn:
                btn.setEnabled(enabled)



class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TMJ Segmentation Pipeline - GUI")
        self.setMinimumSize(1200, 800)

        tabs = QTabWidget()
        self.tab_pipeline = PipelineTab()
        self.tab_inference = InferenceTab()
        self.tab_training = TrainingCurvesTab()
        self.tab_volumes = VolumeChartTab()
        self.tab_comparison = ComparisonViewerTab()
        self.tab_slice = SliceViewerTab()
        self.tab_stl_3d = STL3DViewerTab()
        self.tab_stl_list = STLFilesTab()

        tabs.addTab(self.tab_pipeline, "Pipeline")
        tabs.addTab(self.tab_inference, "Single Inference")
        tabs.addTab(self.tab_training, "Training Curves")
        tabs.addTab(self.tab_volumes, "Volume Results")
        tabs.addTab(self.tab_comparison, "Comparison Viewer")
        tabs.addTab(self.tab_slice, "Slice Viewer")
        tabs.addTab(self.tab_stl_3d, "STL 3D Viewer")
        tabs.addTab(self.tab_stl_list, "STL Files")
        tabs.currentChanged.connect(self.on_tab_change)
        self.setCentralWidget(tabs)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready")

        # Add permanent GPU info status label
        self.gpu_label = QLabel(get_gpu_status_text())
        self.gpu_label.setStyleSheet("font-weight: bold; padding-right: 15px; color: #555555;")
        self.status.addPermanentWidget(self.gpu_label)


    def on_tab_change(self, idx):
        tab = self.centralWidget().widget(idx)
        if hasattr(tab, 'refresh'):
            tab.refresh()


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 240, 240))
    app.setPalette(palette)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
