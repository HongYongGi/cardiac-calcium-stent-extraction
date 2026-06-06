"""NIfTI 입출력 + voxel volume + 케이스 파일 매칭 유틸.

원본 extract_calcium.py / process_labels.py의 로딩/저장/매칭 동작을 그대로 옮김.
하드코딩 절대경로 없음 — 모든 디렉토리는 호출자가 인자로 전달.
"""

from pathlib import Path

import nibabel as nib
import numpy as np


def load_nifti(path) -> "nib.Nifti1Image":
    """NIfTI 파일을 nibabel 이미지로 로드."""
    return nib.load(str(path))


def load_array(path, dtype=np.float32) -> np.ndarray:
    """NIfTI 파일을 numpy 배열로 로드 (지정 dtype으로 캐스팅)."""
    img = nib.load(str(path))
    return np.asarray(img.dataobj).astype(dtype)


def voxel_volume_mm3(affine) -> float:
    """affine으로부터 voxel 부피(mm^3) 계산 = prod(|diag(affine)[:3]|)."""
    voxel_spacing = np.abs(np.diag(affine)[:3])
    return float(np.prod(voxel_spacing))


def save_mask(mask, affine, header, out_path) -> None:
    """uint8 마스크를 NIfTI로 저장 (부모 디렉토리 자동 생성)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine, header), str(out_path))


def find_ct_for_case(images_dir, case_id) -> "Path | None":
    """003 → images_dir/PostCardiac_003_0000.nii.gz (없으면 None)."""
    p = Path(images_dir) / f"PostCardiac_{case_id}_0000.nii.gz"
    return p if p.exists() else None


def strip_case_name(seg_filename: str) -> str:
    """"PostCardiac_003.nii.gz" → "PostCardiac_003"."""
    return seg_filename.replace(".nii.gz", "")


def case_number(case_full: str) -> str:
    """"PostCardiac_003" → "003"."""
    return case_full.replace("PostCardiac_", "")
