"""ccse 명령행 인터페이스 (argparse 서브커맨드).

원본 연구 스크립트(extract_calcium.py / extract_calcium_stl.py /
merge_calcium_label.py / visualize_calcium.py / visualize_label_merge.py)의
main() 동작을 서브커맨드로 통합한다.

모든 입출력 디렉토리는 CLI 인자이며 기본값은 상대경로(./nifti/...)다.
하드코딩 절대경로 없음.

서브커맨드:
    extract       calcium 추출 → output/<case>/calcium.nii.gz (+ stent_minus_calcium) + calcium_summary.csv
    stl           calcium.nii.gz → output/<case>/calcium.stl
    merge         labelsTr + calcium → merged-out/<case>.nii.gz (+ dataset.json)
    viz-calcium   CT | overlay PNG → output/_viz/<case>_overlay.png
    viz-merge     CT | seg | merged seg PNG → output/_viz/<case>_label_merge.png
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from . import niftiio
from .config import LABEL_MAP, ExtractConfig, MergeConfig, StlConfig, VizConfig
from .extract import extract_calcium_from_paths
from .merge import merge_calcium_into_seg, update_dataset_json
from .progress import print_progress
from .stl import calcium_mask_to_stl
from .visualize import overlay_calcium, overlay_label_merge

# 기본 상대경로 (절대경로 하드코딩 금지)
DEFAULT_IMAGES = "./nifti/imagesTr"
DEFAULT_LABELS = "./nifti/labelsTr"
DEFAULT_OUTPUT = "./nifti/output"
DEFAULT_MERGED = "./nifti/labelsTr_calcium"


# ============================================================
# 케이스 목록 결정
# ============================================================
def _seg_targets(labels_dir: Path, cases) -> list:
    """positional cases가 있으면 그 이름들, 없으면 labels_dir/*.nii.gz glob."""
    if cases:
        names = [c if c.endswith(".nii.gz") else f"{c}.nii.gz" for c in cases]
        return [labels_dir / n for n in names]
    return sorted(labels_dir.glob("*.nii.gz"))


def _case_dirs(output_dir: Path, cases) -> list:
    """positional cases가 있으면 output/<case>, 없으면 output/PostCardiac_* 디렉토리."""
    if cases:
        return [output_dir / niftiio.strip_case_name(c) for c in cases]
    return sorted(p for p in output_dir.glob("PostCardiac_*") if p.is_dir())


def _case_names(labels_dir: Path, cases) -> list:
    """positional cases가 있으면 그대로(확장자 제거), 없으면 labels_dir의 케이스명."""
    if cases:
        # extract/merge와 동일하게 'PostCardiac_001' / 'PostCardiac_001.nii.gz' 모두 허용
        return [niftiio.strip_case_name(c) for c in cases]
    return [niftiio.strip_case_name(p.name) for p in sorted(labels_dir.glob("*.nii.gz"))]


# ============================================================
# extract
# ============================================================
def cmd_extract(args) -> int:
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    output_dir = Path(args.output)
    summary_csv = output_dir / "calcium_summary.csv"
    cfg = ExtractConfig(std_multiplier=args.std_multiplier,
                        min_volume_mm3=args.min_volume)

    targets = _seg_targets(labels_dir, args.cases)
    total = len(targets)
    print(f"Calcium 추출 시작: {total}개 케이스")
    print(f"  - ROI: {[LABEL_MAP[l] for l in cfg.roi_labels]} (합집합, stent 제외)")
    print(f"  - threshold: Mean + {cfg.std_multiplier}·Std (stent 제외 ROI 기준)")
    print(f"  - stent(금속)는 ROI에서 제외 → stent 마스크 그대로 유지")
    print(f"  - output: {output_dir}\n")

    start = time.time()
    rows, success, failed = [], 0, []
    for i, seg_path in enumerate(targets, 1):
        case_full = niftiio.strip_case_name(seg_path.name)
        case_id = niftiio.case_number(case_full)
        print_progress(i - 1, total, start, f"processing {case_full}")

        ct_path = niftiio.find_ct_for_case(images_dir, case_id)
        if ct_path is None:
            print(f"    !! CT 없음: {case_full}")
            failed.append(case_full)
            continue

        try:
            r = extract_calcium_from_paths(ct_path, seg_path, cfg)
            out_dir = output_dir / case_full
            niftiio.save_mask(r["calcium_mask"], r["affine"], r["header"],
                              out_dir / "calcium.nii.gz")
            if r["stent_minus_calcium"] is not None:
                niftiio.save_mask(r["stent_minus_calcium"], r["affine"], r["header"],
                                  out_dir / "stent_minus_calcium.nii.gz")

            rows.append({
                "case": case_full, "status": r["status"],
                "roi_voxels": r["roi_voxels"],
                "voxel_volume_mm3": round(r["voxel_volume_mm3"], 5),
                "mean_hu": None if r["mean_hu"] is None else round(r["mean_hu"], 2),
                "std_hu": None if r["std_hu"] is None else round(r["std_hu"], 2),
                "threshold_hu": None if r["threshold_hu"] is None else round(r["threshold_hu"], 2),
                "calcium_voxels": r["calcium_voxels"],
                "calcium_volume_mm3": round(r["calcium_volume_mm3"], 2),
                "stent_voxels": r["stent_voxels"],
                "calcium_in_stent_voxels": r["calcium_in_stent_voxels"],
            })
            print(f"    - {case_full}: thr={r['threshold_hu']}, "
                  f"calcium={r['calcium_voxels']}vox "
                  f"({r['calcium_volume_mm3']:.1f}mm³), "
                  f"stent∩calcium={r['calcium_in_stent_voxels']}vox "
                  f"[{r['status']}]")
            success += 1
        except Exception as e:
            print(f"    !! FAILED {case_full}: {e}")
            failed.append(case_full)

    print_progress(total, total, start, "done")

    if rows:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nsummary → {summary_csv}")

    print(f"\n완료: {success}/{total} 성공")
    if failed:
        print(f"실패/스킵: {failed}")
    return 0 if not failed else 1


# ============================================================
# stl
# ============================================================
def cmd_stl(args) -> int:
    output_dir = Path(args.output)
    cfg = StlConfig()

    case_dirs = _case_dirs(output_dir, args.cases)
    total = len(case_dirs)
    print(f"calcium STL 생성: {total}개 케이스")
    print(f"  소스: output/<case>/calcium.nii.gz → calcium.stl")
    print(f"  smoothing sigma={cfg.calcium_smooth_sigma}, min_voxels={cfg.calcium_min_voxels}\n")

    start = time.time()
    ok_cnt, empty, missing = 0, [], []
    for i, cd in enumerate(case_dirs, 1):
        print_progress(i - 1, total, start, f"STL {cd.name}")
        cal_path = cd / "calcium.nii.gz"
        if not cal_path.exists():
            missing.append(cd.name)
            print(f"    !! {cd.name}: calcium.nii.gz 없음")
            continue

        nii = niftiio.load_nifti(cal_path)
        mask = np.asarray(nii.dataobj).astype(np.uint8)
        voxels = int(mask.sum())

        ok, tris = calcium_mask_to_stl(mask, nii.affine, cd / "calcium.stl",
                                       smooth_sigma=cfg.calcium_smooth_sigma,
                                       min_voxels=cfg.calcium_min_voxels)
        if ok:
            ok_cnt += 1
            print(f"    - {cd.name}: voxels={voxels}, tris={tris} -> calcium.stl")
        else:
            empty.append(cd.name)
            print(f"    - {cd.name}: voxels={voxels} -> SKIP (빈/실패)")

    print_progress(total, total, start, "done")
    print(f"\n완료: {ok_cnt}/{total} STL 생성")
    if empty:
        print(f"  빈 마스크/실패: {empty}")
    if missing:
        print(f"  calcium.nii.gz 누락: {missing}")
    return 0 if not missing else 1


# ============================================================
# merge
# ============================================================
def cmd_merge(args) -> int:
    labels_dir = Path(args.labels)
    output_dir = Path(args.output)
    merged_out = Path(args.merged_out)
    cfg = MergeConfig()

    targets = _seg_targets(labels_dir, args.cases)
    total = len(targets)
    print(f"calcium(label {cfg.calcium_label}) 병합: {total}개 케이스 (calcium 우선)")
    print(f"  원본: {labels_dir}")
    print(f"  출력: {merged_out}\n")

    start = time.time()
    total_cal = 0
    ow_sum = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    missing = []
    for i, seg_path in enumerate(targets, 1):
        case = niftiio.strip_case_name(seg_path.name)
        print_progress(i - 1, total, start, f"merging {case}")

        seg_nii = niftiio.load_nifti(seg_path)
        seg = np.asarray(seg_nii.dataobj).astype(np.int16)

        cal_path = output_dir / case / "calcium.nii.gz"
        if cal_path.exists():
            cal = niftiio.load_array(cal_path, dtype=np.uint8)
            merged, info = merge_calcium_into_seg(seg, cal, cfg)
        else:
            missing.append(case)
            merged = seg
            info = {"calcium_voxels": 0,
                    "overwritten": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}}

        merged_out.mkdir(parents=True, exist_ok=True)
        _save_int16(merged, seg_nii.affine, seg_nii.header,
                    merged_out / seg_path.name)

        total_cal += info["calcium_voxels"]
        ow = info["overwritten"]
        for k in ow_sum:
            ow_sum[k] += ow.get(k, 0)
        print(f"    - {case}: calcium={info['calcium_voxels']}vox, "
              f"덮어쓴 라벨 bg={ow.get(0, 0)} aorta={ow.get(1, 0)} "
              f"lv={ow.get(2, 0)} cor={ow.get(3, 0)} stent={ow.get(4, 0)}")

    print_progress(total, total, start, "done")

    if args.dataset_json:
        src_json = Path(args.dataset_json)
        dst_json = merged_out / "dataset.json"
        if update_dataset_json(src_json, dst_json, cfg.calcium_label):
            print(f"  dataset.json (label {cfg.calcium_label} calcium 추가) -> {dst_json}")

    print(f"\n완료: {total}개. calcium 총 {total_cal} voxel")
    print(f"  calcium이 덮어쓴 기존 라벨 합계: "
          f"bg={ow_sum[0]} aorta={ow_sum[1]} lv={ow_sum[2]} "
          f"coronary={ow_sum[3]} stent={ow_sum[4]}")
    if missing:
        print(f"  calcium 누락 케이스: {missing}")
    return 0 if not missing else 1


def _save_int16(arr, affine, header, out_path):
    """merged seg(int16)을 NIfTI로 저장 (병합 결과는 라벨 5까지 보존)."""
    import nibabel as nib
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr.astype(np.int16), affine, header), str(out_path))


# ============================================================
# viz-calcium
# ============================================================
def cmd_viz_calcium(args) -> int:
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    output_dir = Path(args.output)
    viz_dir = output_dir / "_viz"
    cfg = VizConfig()

    cases = _case_names(labels_dir, args.cases)
    total = len(cases)
    print(f"오버레이 PNG 생성: {total}개 케이스")
    print(f"  출력 디렉토리: {viz_dir}\n")

    start = time.time()
    ok_cnt, failed = 0, []
    for i, case in enumerate(cases, 1):
        print_progress(i - 1, total, start, f"overlay {case}")
        out = overlay_calcium(case, images_dir, labels_dir, output_dir, viz_dir, cfg)
        if out is None:
            failed.append(case)
        else:
            ok_cnt += 1
    print_progress(total, total, start, "done")
    print(f"\n완료: {ok_cnt}/{total} PNG 생성")
    if failed:
        print(f"실패/스킵: {failed}")
    return 0 if not failed else 1


# ============================================================
# viz-merge
# ============================================================
def cmd_viz_merge(args) -> int:
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    merged_dir = Path(args.merged)
    output_dir = Path(args.output)
    viz_dir = output_dir / "_viz"
    cfg = VizConfig()

    cases = _case_names(labels_dir, args.cases)
    total = len(cases)
    print(f"calcium 라벨 병합 비교 PNG: {total}개")
    print(f"  출력 디렉토리: {viz_dir}\n")

    start = time.time()
    ok_cnt, failed = 0, []
    for i, case in enumerate(cases, 1):
        print_progress(i - 1, total, start, f"label_merge {case}")
        out = overlay_label_merge(case, images_dir, labels_dir, merged_dir, viz_dir, cfg)
        if out is None:
            failed.append(case)
        else:
            ok_cnt += 1
    print_progress(total, total, start, "done")
    print(f"\n완료: {ok_cnt}/{total} PNG 생성")
    if failed:
        print(f"실패/스킵: {failed}")
    return 0 if not failed else 1


# ============================================================
# centerline (optional)
# ============================================================
def cmd_centerline(args) -> int:
    from .centerline import (
        CenterlineConfig, extract_centerline_from_seg,
        write_centerline_txt, write_centerline_vtk,
    )
    labels_dir = Path(args.labels)
    output_dir = Path(args.output)
    cfg = CenterlineConfig()

    targets = _seg_targets(labels_dir, args.cases)
    total = len(targets)
    print(f"centerline 추출(optional): {total}개 케이스")
    print(f"  - 소스: {labels_dir} (labels aorta={cfg.aorta_label}/lv={cfg.lv_label}/stent={cfg.stent_label})")
    print(f"  - 출력: {output_dir}/<case>/centerline.txt(.vtk)\n")

    start = time.time()
    ok_cnt, failed = 0, []
    for i, seg_path in enumerate(targets, 1):
        case = niftiio.strip_case_name(seg_path.name)
        print_progress(i - 1, total, start, f"centerline {case}")

        seg_nii = niftiio.load_nifti(seg_path)
        seg = np.asarray(seg_nii.dataobj).astype(np.int16)
        pts = extract_centerline_from_seg(seg, seg_nii.affine, cfg, verbose=args.verbose)

        if len(pts) >= 2:
            out_dir = output_dir / case
            write_centerline_txt(pts, out_dir / "centerline.txt")
            write_centerline_vtk(pts, out_dir / "centerline.vtk")
            ok_cnt += 1
            print(f"    - {case}: {len(pts)} points -> centerline.txt(.vtk)")
        else:
            failed.append(case)
            print(f"    - {case}: SKIP (insufficient path: {len(pts)} points)")

    print_progress(total, total, start, "done")
    print(f"\n완료: {ok_cnt}/{total} centerline 생성")
    if failed:
        print(f"실패/스킵: {failed}")
    return 0 if not failed else 1


# ============================================================
# argparse 구성
# ============================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ccse",
        description="심장 CT segmentation 안에서 calcium 추출 / stent 분리 / 병합 / 시각화.")
    sub = parser.add_subparsers(dest="command", required=True)

    # extract
    p_ext = sub.add_parser("extract", help="calcium 추출 → calcium.nii.gz + summary CSV")
    p_ext.add_argument("--images", default=DEFAULT_IMAGES, help="imagesTr 디렉토리")
    p_ext.add_argument("--labels", default=DEFAULT_LABELS, help="labelsTr 디렉토리")
    p_ext.add_argument("--output", default=DEFAULT_OUTPUT, help="출력 디렉토리")
    p_ext.add_argument("--std-multiplier", type=float, default=2.0,
                       help="threshold = mean + k·std 의 k (기본 2.0)")
    p_ext.add_argument("--min-volume", type=float, default=1.0,
                       help="제거할 작은 component 부피 임계 mm³ (기본 1.0)")
    p_ext.add_argument("cases", nargs="*", help="케이스명 (없으면 labels/*.nii.gz 전체)")
    p_ext.set_defaults(func=cmd_extract)

    # stl
    p_stl = sub.add_parser("stl", help="calcium.nii.gz → calcium.stl")
    p_stl.add_argument("--output", default=DEFAULT_OUTPUT, help="출력 디렉토리")
    p_stl.add_argument("cases", nargs="*", help="케이스명 (없으면 output/PostCardiac_* 전체)")
    p_stl.set_defaults(func=cmd_stl)

    # merge
    p_mrg = sub.add_parser("merge", help="labelsTr + calcium(label 5) 병합")
    p_mrg.add_argument("--labels", default=DEFAULT_LABELS, help="원본 labelsTr 디렉토리")
    p_mrg.add_argument("--output", default=DEFAULT_OUTPUT, help="calcium.nii.gz가 있는 출력 디렉토리")
    p_mrg.add_argument("--merged-out", default=DEFAULT_MERGED, help="병합 seg 저장 디렉토리")
    p_mrg.add_argument("--dataset-json", default=None, help="원본 dataset.json 경로 (선택)")
    p_mrg.add_argument("cases", nargs="*", help="케이스명 (없으면 labels/*.nii.gz 전체)")
    p_mrg.set_defaults(func=cmd_merge)

    # viz-calcium
    p_vc = sub.add_parser("viz-calcium", help="CT | calcium 오버레이 PNG")
    p_vc.add_argument("--images", default=DEFAULT_IMAGES, help="imagesTr 디렉토리")
    p_vc.add_argument("--labels", default=DEFAULT_LABELS, help="labelsTr 디렉토리")
    p_vc.add_argument("--output", default=DEFAULT_OUTPUT, help="출력 디렉토리 (_viz 하위 생성)")
    p_vc.add_argument("cases", nargs="*", help="케이스명 (없으면 labels/*.nii.gz 전체)")
    p_vc.set_defaults(func=cmd_viz_calcium)

    # viz-merge
    p_vm = sub.add_parser("viz-merge", help="CT | seg | merged seg 3패널 PNG")
    p_vm.add_argument("--images", default=DEFAULT_IMAGES, help="imagesTr 디렉토리")
    p_vm.add_argument("--labels", default=DEFAULT_LABELS, help="원본 labelsTr 디렉토리")
    p_vm.add_argument("--merged", default=DEFAULT_MERGED, help="병합 seg(labelsTr_calcium) 디렉토리")
    p_vm.add_argument("--output", default=DEFAULT_OUTPUT, help="출력 디렉토리 (_viz 하위 생성)")
    p_vm.add_argument("cases", nargs="*", help="케이스명 (없으면 labels/*.nii.gz 전체)")
    p_vm.set_defaults(func=cmd_viz_merge)

    # centerline (optional)
    p_cl = sub.add_parser(
        "centerline",
        help="(optional) Aorta∪LV∪stent-lumen centerline → centerline.txt(.vtk)")
    p_cl.add_argument("--labels", default=DEFAULT_LABELS, help="labelsTr 디렉토리")
    p_cl.add_argument("--output", default=DEFAULT_OUTPUT, help="출력 디렉토리 (<case> 하위 생성)")
    p_cl.add_argument("-v", "--verbose", action="store_true", help="anchor/path 디버그 로그")
    p_cl.add_argument("cases", nargs="*", help="케이스명 (없으면 labels/*.nii.gz 전체)")
    p_cl.set_defaults(func=cmd_centerline)

    return parser


def main(argv=None) -> int:
    """콘솔 진입점. ccse = ccse.cli:main."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
