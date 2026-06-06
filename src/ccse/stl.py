"""mask → STL 변환 (numpy 만으로 binary STL 작성).

원본 process_labels.py(write_binary_stl/voxel_to_ras/mask_to_stl)와
extract_calcium_stl.py(calcium_mask_to_stl)의 동작을 그대로 옮김.

calcium은 작은 석회화 점 구조이므로 일반 mask보다 smoothing을 약하게,
small-object 제거 임계도 낮게 잡아 미세 calcium을 보존한다.
"""

import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.measure import marching_cubes
from skimage.morphology import remove_small_objects


def write_binary_stl(vertices: np.ndarray, faces: np.ndarray, out_path) -> None:
    """Binary STL 작성.

    vertices: (Nv, 3) float
    faces:    (Nf, 3) int  (vertex indices)
    """
    tri = vertices[faces]                                 # (Nf, 3, 3)
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normals = normals / norms

    n_tri = faces.shape[0]
    header = b"binary STL from labelsTr".ljust(80, b" ")
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_tri))
        # struct: 12 floats + uint16 attribute byte count
        buf = np.zeros(n_tri, dtype=np.dtype([
            ("normal", "<f4", 3),
            ("v0", "<f4", 3),
            ("v1", "<f4", 3),
            ("v2", "<f4", 3),
            ("attr", "<u2"),
        ]))
        buf["normal"] = normals.astype(np.float32)
        buf["v0"] = v0.astype(np.float32)
        buf["v1"] = v1.astype(np.float32)
        buf["v2"] = v2.astype(np.float32)
        f.write(buf.tobytes())


def voxel_to_ras(points_vox: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """voxel (i,j,k) → RAS world 좌표."""
    if points_vox.size == 0:
        return points_vox.astype(np.float64)
    h = np.column_stack([points_vox, np.ones(points_vox.shape[0])])
    return (affine @ h.T).T[:, :3]


def mask_to_stl(mask, affine, out_path, smooth_sigma: float = 0.8,
                min_object_voxels: int = 50) -> bool:
    """Binary mask → marching cubes → binary STL. 성공 여부 반환."""
    if mask.sum() == 0:
        return False

    # 작은 노이즈 제거 + hole filling
    mask = remove_small_objects(mask.astype(bool), min_size=min_object_voxels)
    mask = binary_fill_holes(mask)
    if mask.sum() == 0:
        return False

    # gaussian smoothing → marching cubes (level=0.5)
    vol = gaussian_filter(mask.astype(np.float32), sigma=smooth_sigma)
    try:
        verts, faces, _, _ = marching_cubes(vol, level=0.5)
    except (ValueError, RuntimeError):
        return False

    # verts는 (i, j, k) voxel index 기준 → RAS로 변환
    verts_ras = voxel_to_ras(verts, affine)
    write_binary_stl(verts_ras, faces, out_path)
    return True


def calcium_mask_to_stl(mask, affine, out_path, smooth_sigma: float = 0.5,
                        min_voxels: int = 3) -> "tuple[bool, int]":
    """calcium binary mask → binary STL. (성공여부, 삼각형 수)."""
    if mask.sum() == 0:
        return False, 0

    mask = remove_small_objects(mask.astype(bool), min_size=min_voxels)
    if mask.sum() == 0:
        return False, 0
    # calcium 점 내부의 작은 구멍만 메움 (외형 거의 불변)
    mask = binary_fill_holes(mask)

    vol = gaussian_filter(mask.astype(np.float32), sigma=smooth_sigma)
    try:
        verts, faces, _, _ = marching_cubes(vol, level=0.5)
    except (ValueError, RuntimeError):
        return False, 0

    verts_ras = voxel_to_ras(verts, affine)
    write_binary_stl(verts_ras, faces, out_path)
    return True, len(faces)
