"""labelsTr segmentation + imagesTr CT에서 calcification(석회화) 추출.

알고리즘 (원본 extract_calcium.py에서 그대로 보존):
    - ROI 내부 HU 통계로 threshold = Mean + std_multiplier * Std
    - threshold 초과 voxel을 calcium 후보로 잡고 작은 component 제거
    Reference: https://pubmed.ncbi.nlm.nih.gov/31962117/

이 프로젝트 설정 (사용자 확정):
    - ROI = aorta(1) ∪ lv(2) ∪ coronary(3)   (stent 제외)
      ※ stent 금속은 HU 1400~3071로 calcium(고밀도)과 HU로 구분되지 않아,
        ROI/threshold 계산에서 제외한다. 그렇지 않으면 stent 금속이 통째로
        calcium으로 분류되고 ROI 통계를 오염시켜 경미한 석회화를 놓친다.
    - threshold = Mean + 2 * Std  (stent 제외 ROI HU 기준)
    - calcium은 stent 영역에서 추출되지 않으므로 stent 마스크는 그대로 유지된다.
      (calcium∩stent 지표는 검증용으로 계속 기록 — 정상이면 0)

순수 로직 함수(extract_calcium)는 파일 IO를 하지 않으며 합성 배열로 테스트 가능하다.
"""

from pathlib import Path

import numpy as np
from scipy import ndimage

from .config import ExtractConfig
from . import niftiio


# ============================================================
# calcium 추출
# ============================================================
def remove_small_components(mask: np.ndarray, voxel_volume_mm3: float,
                            min_volume_mm3: float) -> tuple[np.ndarray, int, int]:
    """작은 connected component(<= min_volume_mm3) 제거. (마스크, 제거수, 전체수)."""
    labeled, num = ndimage.label(mask)
    if num == 0:
        return mask, 0, 0
    sizes = np.bincount(labeled.ravel())
    removed = 0
    for i in range(1, num + 1):
        if sizes[i] * voxel_volume_mm3 <= min_volume_mm3:
            mask[labeled == i] = 0
            removed += 1
    return mask, removed, num


def extract_calcium(ct: np.ndarray, seg: np.ndarray, affine,
                    cfg: ExtractConfig = ExtractConfig()) -> dict:
    """단일 케이스에서 calcium 추출 (PURE: 배열 입력 → 결과 dict 반환, 파일 IO 없음).

    결과 dict에는 마스크/통계가 모두 포함된다.
    """
    ct = np.asarray(ct, dtype=np.float32)
    seg = np.asarray(seg, dtype=np.int16)

    voxel_volume = niftiio.voxel_volume_mm3(affine)  # mm^3

    # ROI = roi_labels 합집합 (stent 제외)
    roi = np.isin(seg, cfg.roi_labels)
    roi_voxels = int(roi.sum())

    result = {
        "status": "ok",
        "roi_voxels": roi_voxels,
        "voxel_volume_mm3": voxel_volume,
        "mean_hu": None, "std_hu": None, "threshold_hu": None,
        "calcium_mask": np.zeros_like(seg, dtype=np.uint8),
        "calcium_voxels": 0, "calcium_volume_mm3": 0.0,
        "stent_voxels": int((seg == cfg.stent_label).sum()),
        "calcium_in_stent_voxels": 0,
        "stent_minus_calcium": None,
        "removed_components": 0, "total_components": 0,
    }

    if roi_voxels == 0:
        result["status"] = "empty_roi"
        return result

    # ROI 내부 HU (boolean indexing — 0 HU voxel도 포함하여 정확히 집계)
    roi_hu = ct[roi]
    mean_hu = float(roi_hu.mean())
    std_hu = float(roi_hu.std())
    result["mean_hu"], result["std_hu"] = mean_hu, std_hu

    if std_hu < 1e-6:
        result["status"] = "uniform_roi"
        return result

    threshold = mean_hu + cfg.std_multiplier * std_hu
    result["threshold_hu"] = float(threshold)

    # threshold 초과 + ROI 내부 → calcium 후보
    calcium = (ct > threshold) & roi
    calcium = calcium.astype(np.uint8)

    # 작은 component 제거
    calcium, removed, total_comp = remove_small_components(
        calcium, voxel_volume, cfg.min_volume_mm3)
    result["removed_components"] = removed
    result["total_components"] = total_comp

    n_cal = int(calcium.sum())
    result["calcium_mask"] = calcium
    result["calcium_voxels"] = n_cal
    result["calcium_volume_mm3"] = n_cal * voxel_volume

    # 칼슘 우선: calcium은 ROI(stent 제외)에서만 추출되므로 정상이면 겹침 0.
    # 혹시라도 stent 라벨 voxel이 calcium으로 잡히면(라벨 경계 spillover 등)
    # 그 voxel은 calcium 유지하고 stent에서 제거한 마스크를 별도 저장한다.
    stent_mask = (seg == cfg.stent_label)
    if stent_mask.any():
        overlap = stent_mask & (calcium > 0)
        result["calcium_in_stent_voxels"] = int(overlap.sum())
        if overlap.any():
            result["stent_minus_calcium"] = (
                stent_mask & ~(calcium > 0)).astype(np.uint8)

    return result


def extract_calcium_from_paths(ct_path, seg_path,
                               cfg: ExtractConfig = ExtractConfig()) -> dict:
    """경로에서 로드 → shape 검증 → extract_calcium 호출.

    결과 dict에 'case', 'affine', 'header'를 추가하여 반환한다.
    shape 불일치 시 ValueError 발생.
    """
    ct = niftiio.load_array(ct_path, dtype=np.float32)

    seg_nii = niftiio.load_nifti(seg_path)
    seg = np.asarray(seg_nii.dataobj).astype(np.int16)
    affine = seg_nii.affine
    header = seg_nii.header

    if ct.shape != seg.shape:
        raise ValueError(f"shape mismatch: CT {ct.shape} != seg {seg.shape}")

    result = extract_calcium(ct, seg, affine, cfg)
    result["case"] = niftiio.strip_case_name(Path(seg_path).name)
    result["affine"] = affine
    result["header"] = header
    return result
