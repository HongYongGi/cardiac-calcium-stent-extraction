"""ccse.stl 테스트 — binary STL 작성 포맷(80B 헤더 + uint32 삼각형수 + 50B/삼각형),
calcium_mask_to_stl 반환 (ok, tris).

합성(synthetic) 데이터만 사용.
"""

import struct

import numpy as np
import pytest

from ccse.stl import (
    calcium_mask_to_stl,
    mask_to_stl,
    voxel_to_ras,
    write_binary_stl,
)


def _read_stl_header_and_count(path):
    """STL 파일에서 (헤더 80B, uint32 삼각형 수, 본문 바이트 수)."""
    data = path.read_bytes()
    header = data[:80]
    n_tri = struct.unpack("<I", data[80:84])[0]
    body = data[84:]
    return header, n_tri, len(body)


def test_write_binary_stl_format(tmp_path):
    """단일 삼각형 → 80B 헤더 + uint32(1) + 50B."""
    verts = np.array([[0.0, 0.0, 0.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    out = tmp_path / "tri.stl"

    write_binary_stl(verts, faces, out)

    header, n_tri, body_len = _read_stl_header_and_count(out)
    assert len(header) == 80
    assert n_tri == 1
    assert body_len == 50 * 1
    # 전체 = 80 + 4 + 50
    assert out.stat().st_size == 80 + 4 + 50


def test_write_binary_stl_multi(tmp_path):
    """여러 삼각형: 본문 = 50 * n_tri, 카운트 헤더 일치."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]],
                     dtype=np.float64)
    faces = np.array([[0, 1, 2], [1, 2, 3], [0, 2, 3]], dtype=np.int64)
    out = tmp_path / "multi.stl"
    write_binary_stl(verts, faces, out)

    header, n_tri, body_len = _read_stl_header_and_count(out)
    assert n_tri == 3
    assert body_len == 50 * 3
    assert out.stat().st_size == 84 + 50 * 3


def test_write_binary_stl_normals_unit(tmp_path):
    """기록된 normal이 단위벡터(정상 삼각형)인지 확인."""
    verts = np.array([[0.0, 0.0, 0.0],
                      [2.0, 0.0, 0.0],
                      [0.0, 2.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    out = tmp_path / "n.stl"
    write_binary_stl(verts, faces, out)

    data = out.read_bytes()
    nx, ny, nz = struct.unpack("<3f", data[84:96])
    assert np.linalg.norm([nx, ny, nz]) == pytest.approx(1.0, abs=1e-5)
    # XY 평면 삼각형 → normal은 +Z
    assert abs(nz) == pytest.approx(1.0, abs=1e-5)


def test_voxel_to_ras_diag_affine():
    """대각 affine에서 voxel→RAS가 spacing 스케일과 일치."""
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    pts = np.array([[2, 4, 6], [0, 0, 0]], dtype=np.float64)
    ras = voxel_to_ras(pts, affine)
    assert ras.shape == (2, 3)
    np.testing.assert_allclose(ras[0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(ras[1], [0.0, 0.0, 0.0])


def test_voxel_to_ras_empty():
    """빈 입력은 빈 float 배열 반환."""
    out = voxel_to_ras(np.empty((0, 3)), np.eye(4))
    assert out.size == 0


def test_calcium_mask_to_stl_valid(tmp_path):
    """충분히 큰 calcium blob → (True, tris>0), 유효한 binary STL 작성."""
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[8:13, 8:13, 8:13] = 1   # 5^3 = 125 voxel blob
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    out = tmp_path / "calcium.stl"

    ok, tris = calcium_mask_to_stl(mask, affine, out, smooth_sigma=0.5,
                                   min_voxels=3)
    assert ok is True
    assert tris > 0
    assert out.exists()

    header, n_tri, body_len = _read_stl_header_and_count(out)
    assert n_tri == tris
    assert body_len == 50 * tris
    assert out.stat().st_size == 84 + 50 * tris


def test_calcium_mask_to_stl_empty(tmp_path):
    """빈 마스크 → (False, 0), 파일 미생성."""
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    affine = np.eye(4)
    out = tmp_path / "empty.stl"
    ok, tris = calcium_mask_to_stl(mask, affine, out)
    assert ok is False
    assert tris == 0
    assert not out.exists()


def test_calcium_mask_to_stl_all_too_small(tmp_path):
    """min_voxels 미만 조각만 있으면 제거되어 (False, 0)."""
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[1, 1, 1] = 1   # 1-voxel < min_voxels(3) → 제거
    affine = np.eye(4)
    out = tmp_path / "small.stl"
    ok, tris = calcium_mask_to_stl(mask, affine, out, min_voxels=3)
    assert ok is False
    assert tris == 0


def test_mask_to_stl_general(tmp_path):
    """일반 mask_to_stl: 큰 blob → True, 유효 STL."""
    mask = np.zeros((30, 30, 30), dtype=np.uint8)
    mask[10:20, 10:20, 10:20] = 1   # 1000 voxel > min_object_voxels(50)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    out = tmp_path / "obj.stl"
    ok = mask_to_stl(mask, affine, out, smooth_sigma=0.8, min_object_voxels=50)
    assert ok is True
    assert out.exists()
    header, n_tri, body_len = _read_stl_header_and_count(out)
    assert n_tri > 0
    assert body_len == 50 * n_tri


def test_mask_to_stl_empty(tmp_path):
    """빈 mask → False."""
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    assert mask_to_stl(mask, np.eye(4), tmp_path / "x.stl") is False
