# -*- coding: utf-8 -*-
import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if not (root / "outputs").exists() and (Path(__file__).resolve().parent / "outputs").exists():
    root = Path(__file__).resolve().parent
bb_dir = root / "outputs" / "blackbox_logs"

def get_float(row, *keys, default=0.0):
    for k in keys:
        if k in row and row[k] not in ("", None):
            try:
                return float(row[k])
            except ValueError:
                pass
    return default

def load_run(run_dir: Path):
    s_path = run_dir / "summary.json"
    f_path = run_dir / "frames.csv"
    if not f_path.exists() and not s_path.exists():
        return None
    s = json.loads(s_path.read_text(encoding="utf-8", errors="ignore")) if s_path.exists() else {}
    steps = []
    end_pos = None
    end_yaw = 0.0
    end_bgy = 0.0
    end_bay = 0.0
    end_dt_ms = 0.0
    travel_m = 0.0
    prev_p = None
    if f_path.exists():
        with f_path.open("r", encoding="utf-8", errors="ignore") as fp:
            rdr = csv.DictReader(fp)
            for row in rdr:
                st_str = row.get("state", "")
                init_flag = row.get("initialized", "")
                is_tracking = (st_str == "TRACKING" or st_str.startswith("STATIONARY")) or (init_flag == "1")
                if not is_tracking:
                    continue
                p = [
                    get_float(row, "est_px_m", "px"),
                    get_float(row, "est_py_m", "py"),
                    get_float(row, "est_pz_m", "pz"),
                ]
                step_cm = get_float(row, "step_dist_m", default=-1.0) * 100.0
                if step_cm < 0.0 and prev_p is not None:
                    step_cm = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, prev_p))) * 100.0
                if step_cm >= 0.0:
                    steps.append(step_cm)
                prev_p = p
                end_pos = p
                end_yaw = get_float(row, "est_yaw_deg", "yaw_deg")
                end_bgy = get_float(row, "bg_y_rads", "bgy")
                end_bay = get_float(row, "ba_y_mps2", "bay")
                end_dt_ms = get_float(row, "calib_dt_ms")
                travel_m = get_float(row, "est_travel_m", default=travel_m)
    if end_pos is None:
        end_pos = s.get("final_position_m", [0.0, 0.0, 0.0])
    if travel_m <= 0.0:
        travel_m = float(s.get("estimated_travel_distance_m", 0.0))
    p_norm = math.sqrt(sum(x * x for x in end_pos))
    steps_s = sorted(steps) if steps else [0.0]
    max_step_cm = steps_s[-1]
    p95_step_cm = steps_s[min(len(steps_s) - 1, int(0.95 * len(steps_s)))]
    return {
        "name": run_dir.name,
        "pos": end_pos,
        "p_norm": p_norm,
        "yaw": end_yaw,
        "bgy": end_bgy,
        "bay": end_bay,
        "dt_ms": end_dt_ms,
        "travel": travel_m,
        "max_step_cm": max_step_cm,
        "p95_step_cm": p95_step_cm,
    }

if bb_dir.exists():
    seen = set()
    targets = []
    for pat in ["*104927_live*", "*rot5fixes_104927*", "*rot7fixes_104927*", "*anchor_fix_104927*", "*zero_rot_jump_104927*", "*anchor_gui_104927*"]:
        matches = sorted(bb_dir.glob(pat))
        if matches and matches[-1].name not in seen:
            r = load_run(matches[-1])
            if r:
                seen.add(matches[-1].name)
                targets.append(r)
    print("\n" + "=" * 116)
    print("  rec_20261220_104927_stereo_imu Rotation Stability & Cumulative Drift Benchmark Summary")
    print("=" * 116)
    print(f"{'Run Tag':<44} | {'||End Pos||':>11} | {'End Yaw':>9} | {'bg_y(rad/s)':>11} | {'dt(ms)':>7} | {'MaxStep':>8} | {'Travel':>7}")
    print("-" * 116)
    for r in targets:
        print(f"{r['name']:<44} | {r['p_norm']:>9.4f} m | {r['yaw']:>+7.2f} deg | {r['bgy']:>+11.6f} | {r['dt_ms']:>+7.2f} | {r['max_step_cm']:>6.2f}cm | {r['travel']:>6.2f}m")
    print("=" * 116 + "\n")
else:
    print(f"[WARN] Blackbox directory not found: {bb_dir}")
