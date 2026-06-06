"""합성(synthetic) NIfTI 픽스처 — 환자 데이터 없이 테스트용 볼륨을 생성한다.

40^3 볼륨에 구(sphere) ROI를 만들고 라벨 1/2/3을 채운다.
ROI 내부에 고-HU calcium voxel 몇 개와, 선택적으로 stent(label 4) blob을 둔다.
CT 볼륨은 seg와 shape/affine을 공유한다.

라벨 규약: 1=aorta, 2=lv, 3=coronary, 4=stent (calcium=5는 merge에서만 생성).
"""

import numpy as np
import nibabel as nib
import pytest


VOL = 40                      # 볼륨 한 변 (voxel)
SPACING = (0.5, 0.5, 0.5)     # mm — voxel_volume = 0.125 mm^3
BASE_HU = 50.0                # ROI 연부조직 기본 HU
CALCIUM_HU = 1500.0           # 고밀도 calcium HU (threshold 훨씬 초과)


def _affine():
    """RAS+ 대각 affine (0.5mm isotropic)."""
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = SPACING[0]
    aff[1, 1] = SPACING[1]
    aff[2, 2] = SPACING[2]
    return aff


def _sphere(shape, center, radius):
    """center/radius(voxel)로 구 boolean mask 생성."""
    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    d2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return d2 <= radius ** 2


def _build_volumes(with_stent=True, uniform_ct=False, empty_roi=False):
    """seg/ct numpy 배열과 affine을 생성.

    - 큰 구(label 1=aorta), 그 안 작은 구(label 2=lv), 점 구(label 3=coronary)
    - ROI 내부 고-HU voxel 클러스터(calcium 후보) + 노이즈 1-voxel 점(작은 component)
    - with_stent: label 4 blob 추가
    - uniform_ct: ROI 내부 HU를 모두 동일하게 (std=0 → uniform_roi)
    - empty_roi: ROI 라벨(1/2/3)을 전혀 두지 않음
    """
    shape = (VOL, VOL, VOL)
    seg = np.zeros(shape, dtype=np.int16)
    ct = np.zeros(shape, dtype=np.float32)

    if not empty_roi:
        aorta = _sphere(shape, (20, 20, 20), 12)
        lv = _sphere(shape, (20, 20, 14), 5)
        coronary = _sphere(shape, (20, 28, 28), 2)
        seg[aorta] = 1
        seg[lv] = 2
        seg[coronary] = 3
        roi = (seg == 1) | (seg == 2) | (seg == 3)
        ct[roi] = BASE_HU

        if not uniform_ct:
            # 약간의 변동을 줘서 std>0 보장 (재현성 위해 결정적 패턴)
            roi_idx = np.argwhere(roi)
            ct[tuple(roi_idx[::3].T)] = BASE_HU + 20.0
            ct[tuple(roi_idx[1::3].T)] = BASE_HU - 10.0

            # calcium 후보: ROI 내부 3x3x3 고-HU 큐브 (충분히 큰 component)
            ct[18:21, 18:21, 18:21] = CALCIUM_HU
            seg[18:21, 18:21, 18:21] = np.where(
                seg[18:21, 18:21, 18:21] == 0, 1, seg[18:21, 18:21, 18:21])

            # 노이즈: ROI 내부 1-voxel 고-HU 점 (작은 component → 제거 대상)
            ct[10, 20, 20] = CALCIUM_HU
            seg[10, 20, 20] = 1

    if with_stent:
        stent = _sphere(shape, (30, 30, 30), 3)
        seg[stent] = 4
        # stent 자체도 금속이라 고-HU지만 ROI 제외이므로 통계엔 안 들어감
        ct[stent] = CALCIUM_HU

    return ct, seg, _affine()


def _write_pair(tmp_dir, case, ct, seg, affine):
    """imagesTr/labelsTr 레이아웃으로 NIfTI 저장. (ct_path, seg_path) 반환."""
    images = tmp_dir / "imagesTr"
    labels = tmp_dir / "labelsTr"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    ct_path = images / f"{case}_0000.nii.gz"
    seg_path = labels / f"{case}.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_path))
    nib.save(nib.Nifti1Image(seg.astype(np.int16), affine), str(seg_path))
    return ct_path, seg_path


# --------------------------------------------------------------------------
# 픽스처
# --------------------------------------------------------------------------
@pytest.fixture
def affine():
    return _affine()


@pytest.fixture
def voxel_vol_mm3():
    return float(np.prod(SPACING))


@pytest.fixture
def synth_arrays():
    """기본 케이스: stent 포함, calcium 후보 있음. (ct, seg, affine)."""
    return _build_volumes(with_stent=True)


@pytest.fixture
def synth_no_stent():
    return _build_volumes(with_stent=False)


@pytest.fixture
def synth_uniform_roi():
    return _build_volumes(with_stent=False, uniform_ct=True)


@pytest.fixture
def synth_empty_roi():
    return _build_volumes(with_stent=True, empty_roi=True)


@pytest.fixture
def synth_case_files(tmp_path):
    """디스크에 NIfTI 쌍을 쓰고 경로를 돌려준다. (ct_path, seg_path, tmp_path)."""
    ct, seg, aff = _build_volumes(with_stent=True)
    case = "PostCardiac_001"
    ct_path, seg_path = _write_pair(tmp_path, case, ct, seg, aff)
    return ct_path, seg_path, tmp_path


@pytest.fixture
def constants():
    """테스트에서 공유하는 상수."""
    return {
        "VOL": VOL,
        "SPACING": SPACING,
        "BASE_HU": BASE_HU,
        "CALCIUM_HU": CALCIUM_HU,
        "VOXEL_VOL": float(np.prod(SPACING)),
    }
