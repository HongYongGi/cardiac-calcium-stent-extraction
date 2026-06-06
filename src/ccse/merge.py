"""labelsTr segmentation에 calcium을 label 5로 병합 (calcium 우선).

원본 labelsTr는 보존하고, 결과를 별도 디렉토리에 저장한다.
calcium voxel(calcium.nii.gz > 0)은 기존 라벨(aorta/lv/coronary/stent)을
덮어쓰고 5로 설정한다 (= 칼슘 우선).

dataset.json 갱신본(label 5: calcium 추가)도 함께 저장.

순수 로직 함수(merge_calcium_into_seg)는 파일 IO를 하지 않는다.
"""

import json
from pathlib import Path

import numpy as np

from .config import MergeConfig


def merge_calcium_into_seg(seg: np.ndarray, calcium_mask: np.ndarray,
                           cfg: MergeConfig = MergeConfig()) -> tuple[np.ndarray, dict]:
    """calcium을 segmentation에 병합 (calcium 우선, 기존 라벨 덮어씀).

    반환: (merged_seg int16, info).
    info: {"calcium_voxels": int, "overwritten": {0:.., 1:.., 2:.., 3:.., 4:..}}
    """
    merged = np.asarray(seg).astype(np.int16).copy()
    cal_mask = np.asarray(calcium_mask) > 0

    info = {
        "calcium_voxels": int(cal_mask.sum()),
        "overwritten": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0},
    }
    # 덮어쓰기 전, 어떤 라벨을 덮는지 집계
    for lbl in (0, 1, 2, 3, 4):
        info["overwritten"][lbl] = int((cal_mask & (merged == lbl)).sum())

    merged[cal_mask] = cfg.calcium_label   # calcium 우선
    return merged, info


def update_dataset_json(src_json_path, dst_json_path, calcium_label: int = 5) -> bool:
    """dataset.json에 labels["calcium"]=5 추가, description에 안내 문구 추가.

    src가 없으면 False 반환.
    """
    src = Path(src_json_path)
    if not src.exists():
        return False

    data = json.loads(src.read_text())
    labels = data.get("labels", {})
    labels["calcium"] = calcium_label
    data["labels"] = labels
    data["description"] = (data.get("description", "") +
                           " (+ calcium label 5)").strip()

    dst = Path(dst_json_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return True
