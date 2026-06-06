# cardiac-calcium-stent-extraction (`ccse`)

> Extract coronary/aortic **calcification** from cardiac CT while keeping the
> **metallic stent** mask separate — all computed *inside* existing segmentation
> masks (NIfTI). HU-threshold based, calcium/stent-centric.

`ccse` is a clean, installable Python package rebuilt from a set of research
scripts. It takes a cardiac CT volume plus its multi-label segmentation, finds
calcium voxels by an adaptive HU threshold within an anatomical ROI, and emits
calcium masks, an STL surface, a merged label map, and QA overlay images.

---

## Project purpose

Cardiac CT post-processing pipelines need to separate **dense calcium** from
**implanted metallic stents**. Both appear as very bright voxels, which makes
them easy to confuse. The goal of `ccse` is to:

1. **Extract calcification** as its own label, derived *inside* the cardiac
   segmentation masks (aorta, left ventricle, coronary).
2. **Keep the metallic stent mask intact and separate** — calcium is never
   pulled out of the stent region, so the two never get conflated.

Reference for the clinical / methodological background:
<https://pubmed.ncbi.nlm.nih.gov/31962117/>

---

## Algorithm and why the stent is excluded from the ROI

Calcium is detected by a per-case adaptive HU threshold computed over an
anatomical region of interest (ROI):

1. **ROI** = union of `aorta(1) ∪ lv(2) ∪ coronary(3)`.
   The **stent (label 4) is deliberately EXCLUDED** from the ROI.
2. **HU statistics** are taken over all ROI voxels (boolean-indexed; 0-HU voxels
   included):

   ```
   threshold = mean_hu + std_multiplier * std_hu     # default std_multiplier = 2.0
   ```

3. **Calcium candidate** = `(ct > threshold) & roi`.
4. **Connected-component cleanup**: components with volume ≤ `min_volume_mm3`
   (default `1.0 mm³`) are removed to suppress speckle noise.
5. Because the ROI never includes the stent, **calcium is never extracted from
   the stent region**, so the stent mask stays intact. The pipeline still records
   `calcium ∩ stent` voxel count for validation (should be `0` in normal cases).
   If any overlap occurs due to label-boundary spillover, the calcium is kept and
   a `stent_minus_calcium` mask is emitted.

### Why exclude the stent

A metallic stent has HU values in roughly the **~1400–3071** range. That range is
**indistinguishable from dense calcium by HU alone**. If stent voxels were left in
the ROI, they would:

- dominate the `mean_hu` / `std_hu` statistics, inflating the threshold and
  **masking subtle (low-contrast) calcium**, and
- be misclassified as calcium themselves, contaminating the result.

Excluding the stent from the ROI keeps the threshold representative of true
tissue/calcium contrast and keeps the metal mask cleanly separated.

---

## Label convention (this dataset)

| Label | Name      |
|------:|-----------|
| 1     | aorta     |
| 2     | lv        |
| 3     | coronary  |
| 4     | stent     |
| 5     | calcium   |

`calcium = 5` is the merged label produced by this package.

---

## Installation

Requires **Python ≥ 3.10**. Dependencies: `numpy`, `nibabel`, `scipy`,
`scikit-image`, `Pillow`. (No SimpleITK / no matplotlib — visualization uses PIL
to avoid a NumPy 2.x conflict.)

```bash
pip install -e .
```

This installs the `ccse` console entry point.

---

## Input / output layout

Input follows an nnU-Net-style layout:

```
nifti/
  imagesTr/PostCardiac_<case>_0000.nii.gz   # CT volume
  labelsTr/PostCardiac_<case>.nii.gz        # segmentation (labels 1-4)
```

The extraction step produces, per case:

```
nifti/output/
  calcium_summary.csv                       # one row per case (stats + counts)
  <case>/
    calcium.nii.gz                          # calcium mask (binary, uint8)
    calcium.stl                             # calcium surface (from stl subcommand)
    stent_minus_calcium.nii.gz              # only if calcium ∩ stent overlap occurs
    centerline.txt / centerline.vtk         # optional, from centerline subcommand
```

The merge step writes a merged segmentation (labels 1–5) to its own output dir,
and the visualization steps write QA panels to a viz directory.

---

## CLI usage

All input/output directories are CLI arguments — there are **no hardcoded paths**.
Defaults are relative (e.g. `./nifti/imagesTr`, `./nifti/labelsTr`,
`./nifti/output`). Each subcommand accepts an optional trailing list of `cases`
to process a subset; omit it to process every case found.

### `extract` — core calcium extraction

```bash
ccse extract \
  --images ./nifti/imagesTr \
  --labels ./nifti/labelsTr \
  --output ./nifti/output \
  --std-multiplier 2.0 \
  --min-volume 1.0
# specific cases only:
ccse extract --images ./nifti/imagesTr --labels ./nifti/labelsTr \
  --output ./nifti/output PostCardiac_003 PostCardiac_007
```

Writes `output/<case>/calcium.nii.gz` (+ `stent_minus_calcium.nii.gz` when
needed) and appends to `output/calcium_summary.csv`.

### `stl` — calcium surface mesh

```bash
ccse stl --output ./nifti/output
```

Builds `output/<case>/calcium.stl` from each `calcium.nii.gz`.

### `merge` — merge calcium as label 5

```bash
ccse merge \
  --labels ./nifti/labelsTr \
  --output ./nifti/output \
  --merged-out ./nifti/labelsTr_calcium \
  --dataset-json ./nifti/dataset.json
```

Overwrites underlying labels with calcium label `5` and (optionally) updates
`dataset.json` to register the new `calcium` label.

### `viz-calcium` — calcium overlay QA

```bash
ccse viz-calcium \
  --images ./nifti/imagesTr \
  --labels ./nifti/labelsTr \
  --output ./nifti/output
```

Renders a CT | overlay panel (aorta/lv/coronary/stent + calcium) at the slice
with the most calcium.

### `viz-merge` — original-vs-merged QA

```bash
ccse viz-merge \
  --images ./nifti/imagesTr \
  --labels ./nifti/labelsTr \
  --merged ./nifti/labelsTr_calcium \
  --output ./nifti/output
```

Renders a 3-panel image: CT | original seg (labels 1–4) | merged seg (labels 1–5)
at the slice with the most label-5 voxels.

### `centerline` — aorta centerline *(optional)*

```bash
ccse centerline --labels ./nifti/labelsTr --output ./nifti/output [-v]
```

An **auxiliary** feature, separate from the calcium/stent flow. From a single
segmentation it builds an Aorta(1) ∪ LV(2) ∪ stent-lumen(4) union (the stent
cage is filled via its 3D convex hull), then traces an anchor-guided
minimum-cost path (LV apex → stent centroid → aorta top) over a
distance-transform cost map using `skimage.graph.MCP_Geometric`. Writes
`output/<case>/centerline.txt` (RAS world, `x, y, z` per line) and
`centerline.vtk` (ASCII polyline). No extra dependencies beyond
scipy/scikit-image; no `post_cardiac`/SimpleITK coupling.

Every batch loop shows a tqdm-style progress bar and prints a final
success/fail summary.

---

## Notes

- **No patient data** is included in this repository. The test suite generates
  purely **synthetic** NIfTI volumes; `.gitignore` excludes `nifti/`, `*.nii.gz`,
  `*.stl`, and `__pycache__/`.
- Pure-logic functions (calcium extraction, threshold computation, label merge)
  do no file IO and are unit-tested on synthetic arrays.

---

## License

Released under the **MIT License**.

---

## 한국어 요약

`ccse`는 심장 CT(NIfTI)의 분할 마스크 **내부에서** 석회화(calcium)를 추출하고,
금속 스텐트(stent) 마스크는 별도로 유지하는 설치형 파이썬 패키지입니다.

- **ROI** = 대동맥(1) ∪ 좌심실(2) ∪ 관상동맥(3). **스텐트(4)는 ROI에서 제외**합니다.
  금속 스텐트의 HU(약 1400–3071)는 치밀 석회화와 HU만으로는 구별되지 않아, ROI 통계를
  오염시키고 미세 석회화를 가릴 수 있기 때문입니다.
- HU 임계값: `threshold = mean_hu + std_multiplier * std_hu` (기본 `std_multiplier = 2.0`).
- 석회화 후보 = `(ct > threshold) & roi`, 이후 부피 ≤ `min_volume_mm3`(기본 `1.0 mm³`)인
  연결 요소는 제거합니다.
- 라벨 규약: `1=대동맥, 2=좌심실, 3=관상동맥, 4=스텐트, 5=석회화`.
- 설치: `pip install -e .`
- 하위 명령: `extract`, `stl`, `merge`, `viz-calcium`, `viz-merge`, `centerline`(optional).
- 환자 데이터는 포함되지 않으며, 테스트는 합성 NIfTI를 사용합니다.
- 참고 문헌: <https://pubmed.ncbi.nlm.nih.gov/31962117/>
- 라이선스: MIT.
