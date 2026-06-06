"""ccse — cardiac calcium/stent extraction package.

심장 CT segmentation 마스크 안에서 석회화(calcium)를 추출하고
금속 stent 마스크는 분리해 유지한다.
"""

__version__ = "0.1.0"

from .centerline import extract_centerline, extract_centerline_from_seg
from .extract import extract_calcium, extract_calcium_from_paths
from .merge import merge_calcium_into_seg
from .stl import calcium_mask_to_stl

__all__ = [
    "__version__",
    "extract_calcium",
    "extract_calcium_from_paths",
    "merge_calcium_into_seg",
    "calcium_mask_to_stl",
    # optional
    "extract_centerline",
    "extract_centerline_from_seg",
]
