"""PIL 기반 오버레이 패널 PNG 생성 (matplotlib이 NumPy 2.x와 충돌하므로 PIL 사용).

- overlay_calcium: calcium이 가장 많은 axial 슬라이스에서 CT(window 적용) 그레이
  배경 위에 aorta/lv/coronary/stent + calcium 마스크를 반투명 색으로 오버레이.
  (좌: CT, 우: 오버레이 + 범례)
- overlay_label_merge: 3패널(CT | 원본 seg 1~4 | calcium 병합 seg 1~5)로
  calcium(5)이 기존 라벨을 어떻게 덮어쓰는지 비교.

원본 visualize_calcium.py / visualize_label_merge.py의 렌더링 동작을 그대로 옮김.
모든 디렉토리는 호출자가 인자로 전달 — 하드코딩 절대경로 없음.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import VizConfig

LABEL_VAL = {"aorta": 1, "lv": 2, "coronary": 3, "stent": 4}
NAMES = {1: "aorta", 2: "lv", 3: "coronary", 4: "stent", 5: "calcium"}


def window_to_uint8(ct_slice: np.ndarray, win_center: float, win_width: float) -> np.ndarray:
    """CT 슬라이스에 window를 적용해 0~255 uint8로 변환."""
    lo = win_center - win_width / 2
    hi = win_center + win_width / 2
    arr = np.clip((ct_slice - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def orient_axial(sl: np.ndarray) -> np.ndarray:
    """(i,j) axial slice를 보기 좋게 회전(머리 위쪽). 단순 transpose+flip."""
    return np.flipud(sl.T)


def blend(base_rgb: np.ndarray, mask: np.ndarray, color, alpha: float) -> None:
    """base_rgb(H,W,3 uint8)에 mask 영역을 color로 alpha 블렌딩 (in-place)."""
    if not mask.any():
        return
    m = mask.astype(bool)
    for c in range(3):
        ch = base_rgb[..., c]
        ch[m] = (ch[m] * (1 - alpha) + color[c] * alpha).astype(np.uint8)


def _load_font(size: int):
    """Helvetica 우선, 없으면 기본 폰트로 폴백."""
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def overlay_calcium(case, images_dir, labels_dir, output_dir, viz_dir, cfg: VizConfig = VizConfig()) -> "Path | None":
    """calcium 오버레이 PNG 생성 (좌: CT, 우: 오버레이 + 범례).

    calcium voxel이 가장 많은 axial(z) 슬라이스를 골라
    aorta/lv/coronary/stent + calcium 마스크를 반투명 색으로 합성한다.
    """
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    output_dir, viz_dir = Path(output_dir), Path(viz_dir)

    ct_path = images_dir / f"{case}_0000.nii.gz"
    seg_path = labels_dir / f"{case}.nii.gz"
    cal_path = output_dir / case / "calcium.nii.gz"
    for p in (ct_path, seg_path, cal_path):
        if not p.exists():
            print(f"  !! 누락: {p.name}")
            return None

    ct = np.asarray(nib.load(str(ct_path)).dataobj).astype(np.float32)
    seg = np.asarray(nib.load(str(seg_path)).dataobj).astype(np.int16)
    cal = np.asarray(nib.load(str(cal_path)).dataobj).astype(np.uint8)

    # calcium voxel이 가장 많은 axial(z) 슬라이스 선택
    z_counts = cal.reshape(-1, cal.shape[2]).sum(axis=0)
    z = int(np.argmax(z_counts))
    if z_counts[z] == 0:
        z = ct.shape[2] // 2

    ct_sl = orient_axial(ct[:, :, z])
    seg_sl = orient_axial(seg[:, :, z])
    cal_sl = orient_axial(cal[:, :, z])

    gray = window_to_uint8(ct_sl, cfg.win_center, cfg.win_width)
    base = np.stack([gray, gray, gray], axis=-1)   # (H,W,3)

    # 좌: CT 원본, 우: 오버레이
    left = base.copy()
    right = base.copy()
    for name in ("aorta", "lv", "coronary", "stent"):
        blend(right, seg_sl == LABEL_VAL[name], cfg.colors[name], cfg.overlay_alpha)
    blend(right, cal_sl > 0, cfg.colors["calcium"], cfg.calcium_alpha)

    panel = np.concatenate([left, np.full((left.shape[0], 4, 3), 255, np.uint8),
                            right], axis=1)
    img = Image.fromarray(panel, "RGB")
    if cfg.upscale > 1:
        img = img.resize((img.width * cfg.upscale, img.height * cfg.upscale),
                         Image.NEAREST)

    # 범례 + 제목 바 (하단)
    legend_h = 96
    canvas = Image.new("RGB", (img.width, img.height + legend_h), (20, 20, 20))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    fsmall = _load_font(16)

    n_cal = int((cal_sl > 0).sum())
    draw.text((10, img.height + 6),
              f"{case}   axial z={z}   (left: CT  /  right: overlay)   "
              f"calcium px in slice={n_cal}",
              fill=(240, 240, 240), font=fsmall)

    # 색상 범례
    x, y = 10, img.height + 38
    for name in ("aorta", "lv", "coronary", "stent", "calcium"):
        draw.rectangle([x, y, x + 22, y + 22], fill=cfg.colors[name])
        draw.text((x + 28, y + 2), name, fill=(240, 240, 240), font=fsmall)
        x += 28 + 12 + draw.textlength(name, font=fsmall) + 24

    viz_dir.mkdir(parents=True, exist_ok=True)
    out = viz_dir / f"{case}_overlay.png"
    canvas.save(out)
    print(f"  - {case}: z={z}, calcium px={n_cal} -> {out.name}")
    return out


def overlay_label_merge(case, images_dir, labels_dir, labels_calcium_dir, viz_dir, cfg: VizConfig = VizConfig()) -> "Path | None":
    """calcium 라벨 병합 before/after 비교 PNG (3패널).

    CT 원본 | 원본 seg(label 1~4) | calcium 병합 seg(label 1~5, calcium 강조).
    calcium(5) 가장 많은 axial 슬라이스에서, calcium이 기존 라벨을 어떻게
    덮어쓰는지(calcium 우선) 시각적으로 보여준다.
    """
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    labels_calcium_dir, viz_dir = Path(labels_calcium_dir), Path(viz_dir)

    ct_p = images_dir / f"{case}_0000.nii.gz"
    seg_p = labels_dir / f"{case}.nii.gz"
    cal_seg_p = labels_calcium_dir / f"{case}.nii.gz"
    for p in (ct_p, seg_p, cal_seg_p):
        if not p.exists():
            print(f"  !! 누락: {p}")
            return None

    ct = np.asarray(nib.load(str(ct_p)).dataobj).astype(np.float32)
    seg = np.asarray(nib.load(str(seg_p)).dataobj).astype(np.int16)
    cseg = np.asarray(nib.load(str(cal_seg_p)).dataobj).astype(np.int16)

    # calcium(5) 가장 많은 axial 슬라이스
    cal = (cseg == 5)
    zc = cal.reshape(-1, cal.shape[2]).sum(axis=0)
    z = int(np.argmax(zc)) if zc.max() > 0 else ct.shape[2] // 2

    ct_sl = orient_axial(ct[:, :, z])
    seg_sl = orient_axial(seg[:, :, z])
    cseg_sl = orient_axial(cseg[:, :, z])
    gray = window_to_uint8(ct_sl, cfg.win_center, cfg.win_width)
    base = np.stack([gray] * 3, axis=-1)

    def overlay_seg(gray_rgb, seg_sl_, labels):
        out = gray_rgb.copy()
        for lbl in labels:
            alpha = cfg.calcium_alpha if lbl == 5 else cfg.overlay_alpha
            blend(out, seg_sl_ == lbl, cfg.colors[NAMES[lbl]], alpha)
        return out

    p_ct = base
    p_orig = overlay_seg(base, seg_sl, (1, 2, 3, 4))           # 원본 4라벨
    p_merge = overlay_seg(base, cseg_sl, (1, 2, 3, 4, 5))      # calcium 병합

    sep = np.full((base.shape[0], 4, 3), 255, np.uint8)
    panel = np.concatenate([p_ct, sep, p_orig, sep, p_merge], axis=1)
    img = Image.fromarray(panel, "RGB")
    if cfg.upscale > 1:
        img = img.resize((img.width * cfg.upscale, img.height * cfg.upscale), Image.NEAREST)

    legend_h = 100
    canvas = Image.new("RGB", (img.width, img.height + legend_h), (20, 20, 20))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    f = _load_font(17)
    fb = _load_font(19)

    # 패널 제목 (상단)
    w3 = img.width // 3
    for k, t in enumerate(["CT", "original seg (1-4)", "+ calcium (label 5)"]):
        draw.text((w3 * k + 10, 6), t, fill=(250, 250, 120), font=fb)

    n5 = int((cseg_sl == 5).sum())
    draw.text((10, img.height + 6),
              f"{case}   axial z={z}   calcium(label 5) px in slice={n5}   "
              f"(calcium overwrites underlying aorta/lv/coronary)",
              fill=(240, 240, 240), font=f)

    x, y = 10, img.height + 38
    for lbl in (1, 2, 3, 4, 5):
        draw.rectangle([x, y, x + 22, y + 22], fill=cfg.colors[NAMES[lbl]])
        draw.text((x + 28, y + 2), NAMES[lbl], fill=(240, 240, 240), font=f)
        x += 28 + draw.textlength(NAMES[lbl], font=f) + 28

    viz_dir.mkdir(parents=True, exist_ok=True)
    out = viz_dir / f"{case}_label_merge.png"
    canvas.save(out)
    print(f"  - {case}: z={z}, calcium px={n5} -> {out.name}")
    return out
