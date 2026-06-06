"""ccse.merge 테스트 — calcium 우선 병합(label 5), 덮어쓴 라벨 카운트.

합성(synthetic) 데이터만 사용.
"""

import json

import numpy as np
import pytest

from ccse.config import MergeConfig
from ccse.merge import merge_calcium_into_seg, update_dataset_json


def test_calcium_overwrites_to_label5():
    """calcium voxel은 기존 라벨을 덮고 calcium_label(5)이 된다."""
    seg = np.zeros((6, 6, 6), dtype=np.int16)
    seg[0:3, :, :] = 1   # aorta
    seg[3:6, :, :] = 2   # lv

    cal = np.zeros((6, 6, 6), dtype=np.uint8)
    cal[1, 1, 1] = 1     # aorta 위
    cal[4, 4, 4] = 1     # lv 위

    merged, info = merge_calcium_into_seg(seg, cal)

    assert merged[1, 1, 1] == 5
    assert merged[4, 4, 4] == 5
    assert info["calcium_voxels"] == 2
    # merge가 입력 seg를 변형해도 결과는 int16
    assert merged.dtype == np.int16


def test_overwritten_counts_per_label():
    """info['overwritten']에 라벨별로 덮어쓴 voxel 수가 정확히 집계된다."""
    seg = np.zeros((4, 4, 4), dtype=np.int16)
    seg[0] = 0   # bg
    seg[1] = 1   # aorta
    seg[2] = 2   # lv
    seg[3] = 4   # stent (coronary=3는 없음)

    cal = np.zeros((4, 4, 4), dtype=np.uint8)
    cal[0, 0, 0] = 1   # bg 1개
    cal[1, :, :] = 1   # aorta 16개
    cal[2, 0, :] = 1   # lv 4개
    cal[3, 0, 0] = 1   # stent 1개

    merged, info = merge_calcium_into_seg(seg, cal)

    ow = info["overwritten"]
    assert ow[0] == 1
    assert ow[1] == 16
    assert ow[2] == 4
    assert ow[3] == 0
    assert ow[4] == 1
    assert info["calcium_voxels"] == int((cal > 0).sum())
    # 합계 == calcium voxel 수
    assert sum(ow.values()) == info["calcium_voxels"]


def test_merge_does_not_touch_non_calcium():
    """calcium이 없는 voxel은 원래 라벨 그대로."""
    seg = np.full((3, 3, 3), 2, dtype=np.int16)
    cal = np.zeros((3, 3, 3), dtype=np.uint8)
    cal[0, 0, 0] = 1
    merged, info = merge_calcium_into_seg(seg, cal)
    assert merged[0, 0, 0] == 5
    assert merged[2, 2, 2] == 2          # 건드리지 않음
    assert (merged == 2).sum() == 26


def test_custom_calcium_label():
    """MergeConfig.calcium_label 변경이 반영된다."""
    seg = np.ones((3, 3, 3), dtype=np.int16)
    cal = np.zeros((3, 3, 3), dtype=np.uint8)
    cal[0, 0, 0] = 1
    merged, _ = merge_calcium_into_seg(seg, cal, MergeConfig(calcium_label=7))
    assert merged[0, 0, 0] == 7


def test_empty_calcium_no_change():
    """calcium 마스크가 비면 아무 라벨도 5가 되지 않는다."""
    seg = np.ones((3, 3, 3), dtype=np.int16)
    cal = np.zeros((3, 3, 3), dtype=np.uint8)
    merged, info = merge_calcium_into_seg(seg, cal)
    assert info["calcium_voxels"] == 0
    assert (merged == 5).sum() == 0
    assert sum(info["overwritten"].values()) == 0


# --------------------------------------------------------------------------
# update_dataset_json
# --------------------------------------------------------------------------
def test_update_dataset_json(tmp_path):
    """labels에 calcium=5 추가, description에 접미사 추가."""
    src = tmp_path / "dataset.json"
    dst = tmp_path / "out" / "dataset.json"
    src.write_text(json.dumps({
        "labels": {"background": 0, "aorta": 1},
        "description": "post cardiac",
    }))

    ok = update_dataset_json(src, dst, calcium_label=5)
    assert ok is True

    data = json.loads(dst.read_text())
    assert data["labels"]["calcium"] == 5
    assert data["labels"]["aorta"] == 1
    assert "(+ calcium label 5)" in data["description"]


def test_update_dataset_json_missing_src(tmp_path):
    """src가 없으면 False."""
    src = tmp_path / "nope.json"
    dst = tmp_path / "out.json"
    assert update_dataset_json(src, dst) is False
