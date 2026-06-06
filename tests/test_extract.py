"""ccse.extract 테스트 — threshold 수식, stent ROI 제외, 작은 component 제거,
empty/uniform ROI 상태, calcium∩stent 카운트.

합성(synthetic) NIfTI 데이터만 사용 (환자 데이터 없음).
"""

import numpy as np
import pytest

from ccse.config import ExtractConfig
from ccse.extract import (
    extract_calcium,
    extract_calcium_from_paths,
    remove_small_components,
)


# --------------------------------------------------------------------------
# remove_small_components
# --------------------------------------------------------------------------
def test_remove_small_components_drops_below_threshold():
    """voxel_volume * size <= min_volume_mm3 인 component만 제거된다."""
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    # 큰 덩어리: 27 voxel
    mask[1:4, 1:4, 1:4] = 1
    # 작은 점: 1 voxel
    mask[8, 8, 8] = 1

    voxel_vol = 1.0
    cleaned, n_removed, n_total = remove_small_components(mask, voxel_vol, 1.0)

    assert n_total == 2
    assert n_removed == 1                 # 1-voxel(=1.0mm^3 <= 1.0) 제거
    assert cleaned[8, 8, 8] == 0          # 작은 점 사라짐
    assert cleaned[2, 2, 2] == 1          # 큰 덩어리 유지
    assert cleaned.sum() == 27


def test_remove_small_components_keeps_all_when_large():
    """모든 component가 임계 초과면 아무것도 제거하지 않는다."""
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[1:4, 1:4, 1:4] = 1
    cleaned, n_removed, n_total = remove_small_components(mask, 1.0, 1.0)
    assert n_removed == 0
    assert n_total == 1
    assert cleaned.sum() == 27


def test_remove_small_components_empty_mask():
    """빈 마스크는 (mask, 0, 0)."""
    mask = np.zeros((5, 5, 5), dtype=np.uint8)
    cleaned, n_removed, n_total = remove_small_components(mask, 1.0, 1.0)
    assert n_removed == 0
    assert n_total == 0
    assert cleaned.sum() == 0


# --------------------------------------------------------------------------
# threshold 수식 + 정상 추출
# --------------------------------------------------------------------------
def test_threshold_math(synth_arrays):
    """threshold == mean_hu + std_multiplier * std_hu (ROI = label 1/2/3, stent 제외)."""
    ct, seg, affine = synth_arrays
    cfg = ExtractConfig(std_multiplier=2.0)
    r = extract_calcium(ct, seg, affine, cfg)

    assert r["status"] == "ok"

    # 참조값을 직접 계산: ROI는 라벨 1/2/3 (stent=4 제외)
    roi = np.isin(seg, cfg.roi_labels)
    roi_hu = ct[roi]
    expected_mean = float(roi_hu.mean())
    expected_std = float(roi_hu.std())
    expected_thr = expected_mean + cfg.std_multiplier * expected_std

    assert r["mean_hu"] == pytest.approx(expected_mean)
    assert r["std_hu"] == pytest.approx(expected_std)
    assert r["threshold_hu"] == pytest.approx(expected_thr)


def test_threshold_respects_std_multiplier(synth_arrays):
    """std_multiplier를 바꾸면 threshold가 그에 맞게 변한다."""
    ct, seg, affine = synth_arrays
    r1 = extract_calcium(ct, seg, affine, ExtractConfig(std_multiplier=2.0))
    r3 = extract_calcium(ct, seg, affine, ExtractConfig(std_multiplier=3.0))
    diff = r3["threshold_hu"] - r1["threshold_hu"]
    assert diff == pytest.approx(r1["std_hu"])   # (3-2)*std


def test_stent_excluded_from_roi(synth_arrays, synth_no_stent):
    """stent(4)는 ROI/통계에서 제외되어 threshold가 stent 유무에 영향받지 않는다."""
    ct_s, seg_s, aff = synth_arrays
    ct_n, seg_n, _ = synth_no_stent

    r_s = extract_calcium(ct_s, seg_s, aff)
    r_n = extract_calcium(ct_n, seg_n, aff)

    # stent voxel은 ROI에 포함되지 않으므로 두 케이스의 ROI HU 통계가 동일
    assert r_s["mean_hu"] == pytest.approx(r_n["mean_hu"])
    assert r_s["std_hu"] == pytest.approx(r_n["std_hu"])
    assert r_s["threshold_hu"] == pytest.approx(r_n["threshold_hu"])

    # stent_voxels는 stent 있는 케이스에서만 양수
    assert r_s["stent_voxels"] > 0
    assert r_n["stent_voxels"] == 0


def test_calcium_never_from_stent(synth_arrays):
    """정상 케이스: calcium은 ROI에서만 추출 → calcium∩stent == 0, stent 마스크 보존."""
    ct, seg, affine = synth_arrays
    r = extract_calcium(ct, seg, affine)

    assert r["calcium_voxels"] > 0
    assert r["calcium_in_stent_voxels"] == 0
    assert r["stent_minus_calcium"] is None   # 겹침 없으면 None


def test_small_component_removed_in_pipeline(synth_arrays, constants):
    """1-voxel 노이즈 점은 min_volume_mm3 기준으로 제거된다."""
    ct, seg, affine = synth_arrays
    # voxel_vol = 0.125mm^3. 1-voxel = 0.125 <= 1.0 → 제거.
    r = extract_calcium(ct, seg, affine, ExtractConfig(min_volume_mm3=1.0))
    assert r["removed_components"] >= 1
    assert r["total_components"] >= r["removed_components"]
    # 제거된 노이즈 위치는 calcium이 아님
    assert r["calcium_mask"][10, 20, 20] == 0
    # 큰 calcium 큐브 중심은 남아 있음
    assert r["calcium_mask"][19, 19, 19] == 1


def test_calcium_volume_consistency(synth_arrays, constants):
    """calcium_volume_mm3 == calcium_voxels * voxel_volume_mm3."""
    ct, seg, affine = synth_arrays
    r = extract_calcium(ct, seg, affine)
    assert r["voxel_volume_mm3"] == pytest.approx(constants["VOXEL_VOL"])
    assert r["calcium_volume_mm3"] == pytest.approx(
        r["calcium_voxels"] * r["voxel_volume_mm3"])
    assert r["calcium_mask"].dtype == np.uint8
    assert int(r["calcium_mask"].sum()) == r["calcium_voxels"]


def test_calcium_intersect_stent_zero_normal(synth_arrays):
    """정상 케이스(라벨 disjoint): calcium∩stent == 0, stent_minus_calcium None.

    calcium ⊆ ROI(1/2/3) 이고 stent==4 는 서로 배타적이므로 정상 데이터에서는
    겹침이 구조적으로 0이다 (검증 지표).
    """
    ct, seg, affine = synth_arrays
    r = extract_calcium(ct, seg, affine)
    assert r["calcium_in_stent_voxels"] == 0
    assert r["stent_minus_calcium"] is None


def test_calcium_intersect_stent_recorded(synth_arrays):
    """spillover(라벨이 ROI와 겹칠 때) 기록 경로 검증.

    stent_label을 ROI 라벨(1)과 같게 설정하면 calcium이 'stent'로 간주된 voxel과
    겹치게 되어, calcium_in_stent_voxels가 잡히고 stent_minus_calcium이 생성된다.
    """
    ct, seg, affine = synth_arrays
    # stent_label=1 → label-1(aorta) voxel이 동시에 'stent'로 취급됨 (겹침 강제)
    cfg = ExtractConfig(roi_labels=(1, 2, 3), stent_label=1)
    r = extract_calcium(ct, seg, affine, cfg)

    assert r["calcium_in_stent_voxels"] >= 1
    sm = r["stent_minus_calcium"]
    assert sm is not None
    assert sm.dtype == np.uint8
    # stent_minus_calcium 영역엔 calcium voxel이 없어야 한다
    overlap = (sm > 0) & (r["calcium_mask"] > 0)
    assert int(overlap.sum()) == 0
    # stent - calcium = 원래 stent voxel 수 - 겹친 수
    assert int(sm.sum()) == r["stent_voxels"] - r["calcium_in_stent_voxels"]


# --------------------------------------------------------------------------
# status: empty_roi / uniform_roi
# --------------------------------------------------------------------------
def test_empty_roi_status(synth_empty_roi):
    """ROI 라벨이 전혀 없으면 status == 'empty_roi', threshold None."""
    ct, seg, affine = synth_empty_roi
    r = extract_calcium(ct, seg, affine)
    assert r["status"] == "empty_roi"
    assert r["roi_voxels"] == 0
    assert r["threshold_hu"] is None
    assert r["calcium_voxels"] == 0
    assert int(r["calcium_mask"].sum()) == 0


def test_uniform_roi_status(synth_uniform_roi):
    """ROI HU가 모두 같으면(std≈0) status == 'uniform_roi'."""
    ct, seg, affine = synth_uniform_roi
    r = extract_calcium(ct, seg, affine)
    assert r["status"] == "uniform_roi"
    assert r["roi_voxels"] > 0
    assert r["std_hu"] == pytest.approx(0.0)
    assert r["threshold_hu"] is None
    assert r["calcium_voxels"] == 0


# --------------------------------------------------------------------------
# extract_calcium_from_paths
# --------------------------------------------------------------------------
def test_extract_from_paths(synth_case_files):
    """파일 경로 기반 추출이 case/affine/header를 채워준다."""
    ct_path, seg_path, _ = synth_case_files
    r = extract_calcium_from_paths(ct_path, seg_path)
    assert r["status"] == "ok"
    assert r["case"] == "PostCardiac_001"
    assert r["affine"] is not None
    assert r["header"] is not None
    assert r["calcium_voxels"] > 0


def test_extract_from_paths_shape_mismatch(tmp_path):
    """CT와 seg shape 불일치면 ValueError."""
    import nibabel as nib
    aff = np.eye(4)
    ct = np.zeros((10, 10, 10), dtype=np.float32)
    seg = np.zeros((10, 10, 8), dtype=np.int16)
    ct_path = tmp_path / "PostCardiac_002_0000.nii.gz"
    seg_path = tmp_path / "PostCardiac_002.nii.gz"
    nib.save(nib.Nifti1Image(ct, aff), str(ct_path))
    nib.save(nib.Nifti1Image(seg, aff), str(seg_path))
    with pytest.raises(ValueError):
        extract_calcium_from_paths(ct_path, seg_path)
