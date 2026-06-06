"""(optional) Aorta∪LV∪stent-lumen centerline 추출.

원본 process_labels.py 의 anchor-guided minimum-cost path 알고리즘을 포팅하되,
post_cardiac(.seg.nrrd) / SimpleITK / 하드코딩 절대경로 의존을 모두 제거하고
단일 segmentation(labelsTr, labels 1=aorta / 2=lv / 4=stent)만으로 동작하도록 정리했다.

알고리즘:
    1) union = aorta ∪ lv ∪ stent(convex hull로 lumen 채움)
    2) binary_closing + 작은 컴포넌트 제거 → LV가 포함된 컴포넌트만 사용
    3) cost = 1 / (EDT + ε)  → 관(lumen) 중심을 따라가는 path 비용이 낮음
    4) anchor: LV apex(RAS S 최소) → stent centroid → aorta top(RAS S 최대)
    5) skimage MCP_Geometric (Dijkstra)로 각 segment 연결

이 모듈은 calcium/stent 추출 본질과 분리된 보조(optional) 기능이며,
추가 의존성 없이(scipy/scikit-image만으로) 동작한다.
"""

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt, label as cc_label
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from skimage.graph import MCP_Geometric
from skimage.morphology import remove_small_objects

from .config import CenterlineConfig
from .stl import voxel_to_ras


# ============================================================
# 헬퍼
# ============================================================
def _fill_stent_lumen(stent_mask: np.ndarray) -> np.ndarray:
    """stent voxel들의 3D convex hull을 채워 lumen mask 생성.

    stent는 cage 구조라 내부 lumen voxel이 segmentation에 없음. skeleton/path가
    stent를 통과하도록 외곽 hull 내부를 모두 lumen으로 마킹한다.
    """
    pts = np.array(np.where(stent_mask)).T
    if len(pts) < 10:
        return stent_mask
    try:
        hull = ConvexHull(pts)
        delaunay = Delaunay(pts[hull.vertices])
    except Exception:
        return stent_mask

    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    gi, gj, gk = np.mgrid[
        bbox_min[0]:bbox_max[0] + 1,
        bbox_min[1]:bbox_max[1] + 1,
        bbox_min[2]:bbox_max[2] + 1,
    ]
    grid = np.column_stack([gi.ravel(), gj.ravel(), gk.ravel()])
    inside = delaunay.find_simplex(grid) >= 0
    inside_pts = grid[inside]
    out = stent_mask.copy()
    out[inside_pts[:, 0], inside_pts[:, 1], inside_pts[:, 2]] = True
    return out


def _snap_to_mask(point_vox: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """주어진 voxel 좌표가 mask 밖이면 mask 안에서 가장 가까운 voxel로 스냅."""
    p = np.round(point_vox).astype(int)
    p = np.clip(p, 0, np.array(mask.shape) - 1)
    if mask[tuple(p)]:
        return p
    mask_vox = np.array(np.where(mask)).T
    tree = cKDTree(mask_vox)
    _, idx = tree.query(p)
    return mask_vox[idx]


# ============================================================
# centerline 추출 (anchor-guided minimum-cost path)
# ============================================================
def extract_centerline(aorta_mask: np.ndarray, lv_mask: np.ndarray,
                       stent_mask: np.ndarray, affine: np.ndarray,
                       cfg: CenterlineConfig = CenterlineConfig(),
                       verbose: bool = False) -> np.ndarray:
    """Anchor-guided multi-segment minimum-cost path. RAS world 좌표 (N,3) 반환.

    aorta/lv가 비어있거나 path를 못 찾으면 (0,3) 빈 배열 반환.
    stent centroid를 강제 통과하므로 skeleton+BFS의 우회 문제를 피한다.
    """
    if not aorta_mask.any() or not lv_mask.any():
        if verbose:
            print("      [cl] empty aorta/lv")
        return np.empty((0, 3))

    # stent cage 안 lumen 채우기
    if stent_mask.any():
        stent_lumen = _fill_stent_lumen(stent_mask)
        if verbose:
            print(f"      [cl] stent lumen: {int(stent_mask.sum())} → {int(stent_lumen.sum())} voxels")
    else:
        stent_lumen = stent_mask

    union_mask = aorta_mask | lv_mask | stent_lumen
    mask = binary_closing(union_mask, iterations=cfg.close_iter)
    mask = remove_small_objects(mask, min_size=cfg.min_voxels)
    if not mask.any():
        return np.empty((0, 3))

    # LV가 포함된 컴포넌트만 사용 (descending aorta 등 분리 컴포넌트는 무시).
    # bridge로 억지로 잇지 않아 centerline이 mask 밖으로 나가지 않는다.
    lab, n_cc = cc_label(mask)
    if n_cc > 1:
        lv_labels = lab[lv_mask]
        lv_labels = lv_labels[lv_labels > 0]
        if len(lv_labels) > 0:
            u, c = np.unique(lv_labels, return_counts=True)
            lv_comp_id = int(u[np.argmax(c)])
            mask = (lab == lv_comp_id)
            if verbose:
                print(f"      [cl] {n_cc} components → LV component {lv_comp_id} "
                      f"(size={int(mask.sum())})")

    # cost map: EDT가 클수록(관 중심) cost 낮음
    spacing = np.abs(np.diag(affine[:3, :3]))
    edt = distance_transform_edt(mask, sampling=spacing)
    cost = 1.0 / (edt + 0.5)
    cost[~mask] = 1e9  # mask 외부는 사실상 통행 불가

    # Anchors (voxel index) — 모두 mask(LV-component) 안에서 선택
    # 1) LV apex: LV mask에서 RAS S 좌표 가장 작은 점
    lv_coords = np.array(np.where(lv_mask & mask)).T
    if len(lv_coords) == 0:
        lv_coords = np.array(np.where(lv_mask)).T
    lv_ras_z = (affine @ np.column_stack(
        [lv_coords, np.ones(len(lv_coords))]).T).T[:, 2]
    apex_vox = _snap_to_mask(lv_coords[np.argmin(lv_ras_z)], mask)

    # 2) Stent centroid: stent lumen 평균 → mask 내부로 스냅
    if stent_lumen.any():
        st_coords = np.array(np.where(stent_lumen)).T
        stent_anchor = _snap_to_mask(st_coords.mean(axis=0), mask)
    else:
        stent_anchor = None

    # 3) Aorta top: LV-component mask 안에서 RAS S 좌표 가장 큰 점
    mask_coords = np.array(np.where(mask)).T
    mask_ras_z = (affine @ np.column_stack(
        [mask_coords, np.ones(len(mask_coords))]).T).T[:, 2]
    aorta_top_vox = mask_coords[np.argmax(mask_ras_z)]

    anchors = [apex_vox]
    if stent_anchor is not None:
        anchors.append(stent_anchor)
    anchors.append(aorta_top_vox)

    if verbose:
        for i, a in enumerate(anchors):
            r = (affine @ np.append(a, 1))[:3]
            print(f"      [cl] anchor{i}: vox={a.tolist()}, "
                  f"RAS=({r[0]:.1f}, {r[1]:.1f}, {r[2]:.1f})")

    # Multi-segment MCP
    mcp = MCP_Geometric(cost, sampling=tuple(spacing.tolist()),
                        fully_connected=True)
    full_vox = []
    for i in range(len(anchors) - 1):
        start = tuple(int(v) for v in anchors[i])
        end = tuple(int(v) for v in anchors[i + 1])
        try:
            mcp.find_costs(starts=[start], ends=[end])
            seg = mcp.traceback(end)
        except Exception as e:
            if verbose:
                print(f"      [cl] segment {i} MCP failed: {e}")
            return np.empty((0, 3))
        seg = np.asarray(seg)
        if i == 0:
            full_vox.append(seg)
        else:
            full_vox.append(seg[1:])  # anchor 중복 제거

    if not full_vox:
        return np.empty((0, 3))
    path_vox = np.concatenate(full_vox, axis=0).astype(np.float64)
    coords_ras = voxel_to_ras(path_vox, affine)

    if verbose:
        print(f"      [cl] path len={len(coords_ras)}, "
              f"apex_S={coords_ras[0, 2]:.1f}mm, top_S={coords_ras[-1, 2]:.1f}mm")
    return coords_ras


def extract_centerline_from_seg(seg: np.ndarray, affine: np.ndarray,
                                cfg: CenterlineConfig = CenterlineConfig(),
                                verbose: bool = False) -> np.ndarray:
    """단일 segmentation 배열에서 라벨로 마스크를 만들어 centerline 추출."""
    aorta = (seg == cfg.aorta_label)
    lv = (seg == cfg.lv_label)
    stent = (seg == cfg.stent_label)
    return extract_centerline(aorta, lv, stent, affine, cfg=cfg, verbose=verbose)


# ============================================================
# 출력 (cardiosim 형식)
# ============================================================
def write_centerline_txt(points: np.ndarray, out_path) -> None:
    """centerline.txt: 'x, y, z' 한 줄에 한 점 (RAS world, mm). cardiosim 형식."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for p in points:
            f.write(f"{p[0]:.16g}, {p[1]:.16g}, {p[2]:.16g}\n")


def write_centerline_vtk(points: np.ndarray, out_path) -> None:
    """Legacy VTK polyline (ASCII). cardiosim 형식."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    lines = [
        "# vtk DataFile Version 3.0",
        "Centerline",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n} float",
    ]
    for p in points:
        lines.append(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    lines.append(f"LINES 1 {n + 1}")
    lines.append(str(n) + " " + " ".join(str(i) for i in range(n)))
    out_path.write_text("\n".join(lines) + "\n")
