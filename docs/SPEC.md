# BUILD SPEC — cardiac-calcium-stent-extraction (`ccse`)

This is the **single source of truth** for every agent rebuilding the package.
Implement EXACTLY these interfaces so independently-built modules link up.
Do not invent extra public functions. Match signatures and return types precisely.

## Goal
A clean, installable Python package that extracts **calcification (calcium)** and
keeps the **metallic stent** mask separate, operating *inside* segmentation masks of
cardiac CT (NIfTI). Rebuilt from research scripts; calcium/stent-centric.

Algorithm (must be preserved exactly):
- ROI = union of aorta(1) ∪ lv(2) ∪ coronary(3). **Stent(4) is EXCLUDED** from the ROI
  because metallic stent HU (~1400–3071) is indistinguishable from dense calcium by HU
  and would contaminate ROI statistics, masking subtle calcium.
- HU stats over ROI voxels (boolean-indexed, includes 0-HU voxels):
  `threshold = mean_hu + std_multiplier * std_hu`  (default std_multiplier = 2.0)
- calcium candidate = `(ct > threshold) & roi`
- remove connected components with volume ≤ `min_volume_mm3` (default 1.0 mm³)
- calcium never extracted from stent region, so stent mask stays intact. Still record
  `calcium ∩ stent` voxel count for validation (should be 0 in normal cases). If any
  overlap (label-boundary spillover), keep calcium and emit a `stent_minus_calcium` mask.
- Reference: https://pubmed.ncbi.nlm.nih.gov/31962117/

## Label convention (this dataset)
`1=aorta, 2=lv, 3=coronary, 4=stent, 5=calcium` (calcium = merged label only).

## Package layout (src/ layout, import name `ccse`)
```
src/ccse/
  __init__.py      # version + re-export key public fns
  config.py        # dataclasses for all parameters/labels (no hardcoded abs paths)
  progress.py      # tqdm-style progress bar (Korean labels preserved)
  niftiio.py       # nifti load/save, voxel volume, case-file matching
  stl.py           # binary STL writer, voxel→RAS, mask→STL, calcium mask→STL
  extract.py       # core calcium extraction
  merge.py         # merge calcium as label 5
  visualize.py     # PIL overlay panels (no matplotlib — NumPy 2.x conflict)
  cli.py           # argparse subcommands
tests/
  conftest.py      # synthetic NIfTI fixtures (NO patient data)
  test_*.py
```

## Dependencies (requirements.txt / pyproject)
numpy, nibabel, scipy, scikit-image, Pillow. Python >= 3.10.
(No SimpleITK — centerline/post_cardiac feature is dropped.)

---

## MODULE CONTRACTS

### `ccse/config.py`
```python
from dataclasses import dataclass, field

LABEL_MAP = {1: "aorta", 2: "lv", 3: "coronary", 4: "stent", 5: "calcium"}

@dataclass
class ExtractConfig:
    roi_labels: tuple = (1, 2, 3)     # stent(4) excluded by design
    stent_label: int = 4
    std_multiplier: float = 2.0
    min_volume_mm3: float = 1.0

@dataclass
class MergeConfig:
    calcium_label: int = 5

@dataclass
class StlConfig:
    smooth_sigma: float = 0.8         # general masks
    min_object_voxels: int = 50       # general masks
    calcium_smooth_sigma: float = 0.5 # fine calcium preserved
    calcium_min_voxels: int = 3

@dataclass
class VizConfig:
    win_center: float = 300.0
    win_width: float = 1200.0
    overlay_alpha: float = 0.45
    calcium_alpha: float = 0.85
    upscale: int = 2
    # RGB per label name
    colors: dict = field(default_factory=lambda: {
        "aorta": (60, 160, 255), "lv": (90, 220, 120), "coronary": (255, 200, 40),
        "stent": (190, 110, 255), "calcium": (255, 40, 40)})
```

### `ccse/progress.py`
Preserve the exact Korean tqdm-style format from the originals.
```python
def fmt_time(sec: float) -> str: ...            # "MM:SS"
def print_progress(idx: int, total: int, start: float, task: str) -> None: ...
# prints: "  [idx/total] {20-char █/░ bar} {pct:5.1f}% | 경과: MM:SS | 남은시간: ~MM:SS | task"
```

### `ccse/niftiio.py`
```python
import numpy as np
from pathlib import Path

def load_nifti(path) -> "nibabel.Nifti1Image": ...
def load_array(path, dtype=np.float32) -> np.ndarray: ...     # np.asarray(dataobj).astype(dtype)
def voxel_volume_mm3(affine) -> float: ...                    # prod(|diag(affine)[:3]|)
def save_mask(mask, affine, header, out_path) -> None: ...    # uint8, mkdir parents
def find_ct_for_case(images_dir, case_id) -> Path | None: ... # PostCardiac_{case_id}_0000.nii.gz
# case_id helpers:
def strip_case_name(seg_filename: str) -> str: ...   # "PostCardiac_003.nii.gz" -> "PostCardiac_003"
def case_number(case_full: str) -> str: ...          # "PostCardiac_003" -> "003"
```

### `ccse/stl.py`
```python
import numpy as np
def write_binary_stl(vertices: np.ndarray, faces: np.ndarray, out_path) -> None: ...
def voxel_to_ras(points_vox: np.ndarray, affine: np.ndarray) -> np.ndarray: ...
def mask_to_stl(mask, affine, out_path, smooth_sigma=0.8, min_object_voxels=50) -> bool: ...
def calcium_mask_to_stl(mask, affine, out_path, smooth_sigma=0.5, min_voxels=3) -> tuple[bool, int]:
    # returns (ok, n_triangles)
```
Behavior copied from original `process_labels.write_binary_stl/voxel_to_ras/mask_to_stl`
and `extract_calcium_stl.calcium_mask_to_stl`. Marching cubes level=0.5 on gaussian-smoothed
float mask; verts are (i,j,k) → voxel_to_ras. calcium path: remove_small_objects(min_voxels)
→ binary_fill_holes → smooth → marching_cubes; return (False,0) on empty/failure.

### `ccse/extract.py`
```python
from .config import ExtractConfig
import numpy as np

def remove_small_components(mask, voxel_volume_mm3, min_volume_mm3) -> tuple[np.ndarray, int, int]:
    # (cleaned_mask, n_removed, n_total_components)

def extract_calcium(ct: np.ndarray, seg: np.ndarray, affine, cfg: ExtractConfig = ExtractConfig()) -> dict:
    # PURE: takes arrays, returns result dict. Keys (preserve all):
    #   status: "ok"|"empty_roi"|"uniform_roi", roi_voxels, voxel_volume_mm3,
    #   mean_hu, std_hu, threshold_hu (None until computed),
    #   calcium_mask (uint8 array), calcium_voxels, calcium_volume_mm3,
    #   stent_voxels, calcium_in_stent_voxels,
    #   stent_minus_calcium (uint8 array | None),
    #   removed_components, total_components

def extract_calcium_from_paths(ct_path, seg_path, cfg=ExtractConfig()) -> dict:
    # loads, validates shape match (ValueError on mismatch), calls extract_calcium,
    # adds 'case', 'affine', 'header' to result.
```
Keep the exact statistical logic. `extract_calcium` must be testable on synthetic arrays.

### `ccse/merge.py`
```python
from .config import MergeConfig
import numpy as np

def merge_calcium_into_seg(seg: np.ndarray, calcium_mask: np.ndarray, cfg=MergeConfig()) -> tuple[np.ndarray, dict]:
    # returns (merged_seg int16, info). calcium overwrites underlying labels -> calcium_label(5).
    # info: {"calcium_voxels": int, "overwritten": {0:..,1:..,2:..,3:..,4:..}}

def update_dataset_json(src_json_path, dst_json_path, calcium_label=5) -> bool:
    # add labels["calcium"]=5, append " (+ calcium label 5)" to description. False if src missing.
```

### `ccse/visualize.py`
```python
import numpy as np
from .config import VizConfig

def window_to_uint8(ct_slice, win_center, win_width) -> np.ndarray: ...
def orient_axial(sl) -> np.ndarray: ...      # np.flipud(sl.T)
def blend(base_rgb, mask, color, alpha) -> None: ...  # in-place
def overlay_calcium(case, images_dir, labels_dir, output_dir, viz_dir, cfg=VizConfig()) -> Path | None:
    # left CT | right overlay(aorta/lv/coronary/stent + calcium). picks z with most calcium.
def overlay_label_merge(case, images_dir, labels_dir, labels_calcium_dir, viz_dir, cfg=VizConfig()) -> Path | None:
    # 3-panel: CT | original seg(1-4) | merged seg(1-5). picks z with most label-5.
```
Keep legend/title rendering. Font fallback to ImageFont.load_default() if Helvetica missing.

### `ccse/cli.py`
`argparse` with subcommands; console entry point `ccse = ccse.cli:main`.
All input/output dirs are CLI args (NO hardcoded absolute paths). Defaults are relative
(e.g. `./nifti/imagesTr`, `./nifti/labelsTr`, `./nifti/output`).
Subcommands:
- `ccse extract  --images DIR --labels DIR --output DIR [--std-multiplier 2.0] [--min-volume 1.0] [cases...]`
    → writes output/<case>/calcium.nii.gz (+ stent_minus_calcium.nii.gz) + output/calcium_summary.csv
- `ccse stl      --output DIR [cases...]`        → output/<case>/calcium.stl from calcium.nii.gz
- `ccse merge    --labels DIR --output DIR --merged-out DIR [--dataset-json PATH] [cases...]`
- `ccse viz-calcium  --images DIR --labels DIR --output DIR [cases...]`
- `ccse viz-merge    --images DIR --labels DIR --merged DIR --output DIR [cases...]`
Each batch loop uses progress.print_progress and prints a final success/fail summary.

### `tests/conftest.py` + tests
Generate **synthetic** NIfTI volumes in a tmp dir (NO patient data). e.g. a 40³ volume,
a sphere ROI labeled 1/2/3, a few high-HU voxels for calcium, optional stent label-4 blob.
Tests must cover: threshold math, ROI excludes stent, small-component removal,
empty/uniform ROI status, merge overwrite priority + counts, STL writer produces a valid
binary STL (header 80B + uint4 tri count + 50B/tri), calcium∩stent recording.
Use `pytest`, write fixtures with nibabel.

## Constraints
- NO hardcoded absolute paths anywhere (the original `process_labels.py` had iCloud paths — forbidden).
- NO patient data committed. `.gitignore` must exclude `nifti/`, `*.nii.gz`, `*.stl`, `__pycache__`, etc.
- Keep Korean docstrings/log messages where they were (this is the team's house style).
- Pure-logic functions (extract_calcium, merge, threshold) must not do file IO.
