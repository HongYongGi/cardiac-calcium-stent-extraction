"""파라미터/라벨 dataclass 정의 (하드코딩 절대경로 없음).

이 데이터셋 라벨 체계:
    1=aorta, 2=lv, 3=coronary, 4=stent, 5=calcium (calcium은 merge로만 생성)
"""

from dataclasses import dataclass, field

# 이 데이터셋 라벨 (calcium = merged label only)
LABEL_MAP = {1: "aorta", 2: "lv", 3: "coronary", 4: "stent", 5: "calcium"}


@dataclass
class ExtractConfig:
    """calcium 추출 파라미터.

    stent(4)는 ROI에서 제외 — 금속 HU(~1400~3071)가 고밀도 calcium과
    HU로 구분되지 않아 ROI 통계를 오염시키고 미세 석회화를 가린다.
    """
    roi_labels: tuple = (1, 2, 3)     # stent(4) excluded by design
    stent_label: int = 4
    std_multiplier: float = 2.0
    min_volume_mm3: float = 1.0


@dataclass
class MergeConfig:
    """calcium을 segmentation에 라벨 5로 병합하는 파라미터."""
    calcium_label: int = 5


@dataclass
class StlConfig:
    """mask → STL 변환 파라미터."""
    smooth_sigma: float = 0.8         # general masks
    min_object_voxels: int = 50       # general masks
    calcium_smooth_sigma: float = 0.5  # fine calcium preserved
    calcium_min_voxels: int = 3


@dataclass
class CenterlineConfig:
    """(optional) Aorta∪LV∪stent-lumen centerline 추출 파라미터.

    단일 segmentation(labelsTr)에서 aorta(1)/lv(2)/stent(4) 라벨만으로 동작한다.
    stent는 cage 구조라 lumen voxel이 없으므로 convex hull로 내부를 채운 뒤,
    EDT cost map 위에서 LV apex → stent centroid → aorta top anchor를
    MCP(Dijkstra)로 잇는다 (anchor-guided minimum-cost path).
    """
    aorta_label: int = 1
    lv_label: int = 2
    stent_label: int = 4
    close_iter: int = 4               # Aorta-LV 연결 강화용 binary closing
    min_voxels: int = 200             # 작은 컴포넌트 제거 임계


@dataclass
class VizConfig:
    """PIL 오버레이 시각화 파라미터."""
    win_center: float = 300.0
    win_width: float = 1200.0
    overlay_alpha: float = 0.45
    calcium_alpha: float = 0.85
    upscale: int = 2
    # RGB per label name
    colors: dict = field(default_factory=lambda: {
        "aorta": (60, 160, 255), "lv": (90, 220, 120), "coronary": (255, 200, 40),
        "stent": (190, 110, 255), "calcium": (255, 40, 40)})
