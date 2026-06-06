"""centerline(optional) 모듈 테스트 — 합성 segmentation만 사용."""

import numpy as np

from ccse.centerline import (
    extract_centerline, extract_centerline_from_seg,
    write_centerline_txt, write_centerline_vtk, _fill_stent_lumen,
)


def test_extract_centerline_returns_path(synth_arrays):
    """연결된 aorta∪lv 볼륨에서 RAS world path(>=2점)를 반환한다."""
    ct, seg, affine = synth_arrays
    pts = extract_centerline_from_seg(seg, affine)
    assert pts.ndim == 2 and pts.shape[1] == 3
    assert len(pts) >= 2
    # path 끝점(aorta top)의 S 좌표가 시작점(LV apex)보다 위(>=)에 있어야 한다
    assert pts[-1, 2] >= pts[0, 2]


def test_extract_centerline_no_stent(synth_no_stent):
    """stent가 없어도 aorta∪lv만으로 path를 만든다."""
    ct, seg, affine = synth_no_stent
    pts = extract_centerline_from_seg(seg, affine)
    assert len(pts) >= 2


def test_empty_aorta_or_lv_returns_empty(affine):
    """aorta/lv가 비면 (0,3) 빈 배열."""
    empty = np.zeros((20, 20, 20), dtype=np.int16)
    pts = extract_centerline_from_seg(empty, affine)
    assert pts.shape == (0, 3)


def test_fill_stent_lumen_expands_or_keeps():
    """stent convex hull lumen 채우기는 voxel 수를 줄이지 않는다."""
    stent = np.zeros((20, 20, 20), dtype=bool)
    stent[8:12, 8:12, 8:12] = True
    # 속을 비워 cage 흉내
    stent[9:11, 9:11, 9:11] = False
    filled = _fill_stent_lumen(stent)
    assert filled.sum() >= stent.sum()


def test_write_centerline_txt_format(tmp_path):
    pts = np.array([[1.0, 2.0, 3.0], [4.5, 5.5, 6.5]])
    out = tmp_path / "centerline.txt"
    write_centerline_txt(pts, out)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2
    # 'x, y, z' 형식
    first = [float(v) for v in lines[0].split(",")]
    assert first == [1.0, 2.0, 3.0]


def test_write_centerline_vtk_format(tmp_path):
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    out = tmp_path / "centerline.vtk"
    write_centerline_vtk(pts, out)
    text = out.read_text()
    assert text.startswith("# vtk DataFile Version 3.0")
    assert "DATASET POLYDATA" in text
    assert "POINTS 3 float" in text
    assert "LINES 1 4" in text
