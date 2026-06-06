"""tqdm 스타일 progress 표시 (한국어 라벨 보존).

원본 extract_calcium.py / process_labels.py의 출력 형식을 그대로 유지:
    "  [idx/total] {20칸 █/░ bar} {pct:5.1f}% | 경과: MM:SS | 남은시간: ~MM:SS | task"
"""

import time


def fmt_time(sec: float) -> str:
    """초 → "MM:SS" 문자열."""
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def print_progress(idx: int, total: int, start: float, task: str) -> None:
    """tqdm 스타일 진행 상황 한 줄 출력."""
    elapsed = time.time() - start
    rate = idx / elapsed if elapsed > 0 else 0
    remaining = (total - idx) / rate if rate > 0 else 0
    pct = idx / total * 100 if total else 0
    fill = int(20 * idx / total) if total else 0
    bar = "█" * fill + "░" * (20 - fill)
    print(f"  [{idx}/{total}] {bar} {pct:5.1f}% | 경과: {fmt_time(elapsed)} | "
          f"남은시간: ~{fmt_time(remaining)} | {task}", flush=True)
