# -*- coding: utf-8 -*-
"""
Compare OpenVINS Stereo+IMU vs Mono+IMU Blackbox Logs against Raw EuRoC Ground Truth.
Generates:
  1. Multi-panel comparison chart (stereo_vs_mono_vs_gt.png)
  2. Quantitative phase-by-phase & full-trajectory comparison report (comparison_summary.json & comparison_report.md)
"""
import csv
import glob
import json
import os
import shutil
import sys

_env_root = os.path.dirname(os.path.abspath(sys.executable))
_lib_bin = os.path.join(_env_root, "Library", "bin")
if os.path.isdir(_lib_bin):
    os.environ["PATH"] = _lib_bin + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"C:\Users\14163\Desktop\视觉slam2\OpenVINS-zk-dev (1)\OpenVINS-zk-dev"
RAW_GT_CSV = r"C:\Users\14163\Desktop\视觉slam\data\EuRoC_MH_01_easy\mav0\state_groundtruth_estimate0\data.csv"
ARTIFACT_DIR = r"C:\Users\14163\.gemini\antigravity\brain\d8764594-e309-43d9-b53d-88765618a08c"


def load_summary_json(path: str) -> dict:
    with open(path, "rb") as fb:
        raw = fb.read()
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("gbk", errors="replace")
    # Escape any unescaped Windows backslashes inside JSON string values
    fixed_lines = []
    for ln in txt.splitlines():
        if '"dataset":' in ln:
            ln = ln.replace("\\", "/")
        fixed_lines.append(ln)
    return json.loads("\n".join(fixed_lines))
def find_latest_run(base_dir: str, tag_substr: str) -> str:
    cands = sorted(glob.glob(os.path.join(base_dir, f"*{tag_substr}*")))
    cands = [c for c in cands if os.path.isfile(os.path.join(c, "frames.csv"))]
    if not cands:
        raise FileNotFoundError(f"No blackbox run matching *{tag_substr}* in {base_dir}")
    return cands[-1]


def load_frames_csv(csv_path: str) -> dict:
    cols = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                cols.setdefault(k, []).append(v)
    out = {}
    for k, vals in cols.items():
        if k == "state":
            out[k] = vals
        else:
            out[k] = np.array([float(x) for x in vals], dtype=np.float64)
    return out


def load_raw_euroc_gt(csv_path: str) -> dict:
    ts, px, py, pz, qw, qx, qy, qz, vx, vy, vz, bgx, bgy, bgz, bax, bay, baz = ([] for _ in range(17))
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 17:
                continue
            vals = [float(p) for p in parts[:17]]
            ts.append(vals[0] * 1e-9)
            px.append(vals[1]); py.append(vals[2]); pz.append(vals[3])
            qw.append(vals[4]); qx.append(vals[5]); qy.append(vals[6]); qz.append(vals[7])
            vx.append(vals[8]); vy.append(vals[9]); vz.append(vals[10])
            bgx.append(vals[11]); bgy.append(vals[12]); bgz.append(vals[13])
            bax.append(vals[14]); bay.append(vals[15]); baz.append(vals[16])
    return {
        "ts": np.array(ts),
        "pos": np.column_stack([px, py, pz]),
        "vel": np.column_stack([vx, vy, vz]),
        "bg": np.column_stack([bgx, bgy, bgz]),
        "ba": np.column_stack([bax, bay, baz]),
    }


def umeyama_align(est: np.ndarray, gt: np.ndarray, with_scale: bool = False):
    mu_e = est.mean(axis=0)
    mu_g = gt.mean(axis=0)
    de = est - mu_e
    dg = gt - mu_g
    cov = (dg.T @ de) / len(est)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(U @ Vt) < 0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    var_e = np.mean(np.sum(de ** 2, axis=1))
    scale = (np.sum(S * d) / var_e) if (with_scale and var_e > 1e-12) else 1.0
    t = mu_g - scale * (R @ mu_e)
    aligned = (scale * (R @ est.T)).T + t
    errs = np.linalg.norm(aligned - gt, axis=1)
    return aligned, errs, scale


def compute_phase_rmse(rel_t: np.ndarray, err_3d: np.ndarray, t0: float, t1: float) -> float:
    mask = (rel_t >= t0) & (rel_t < t1)
    if np.count_nonzero(mask) == 0:
        return 0.0
    return float(np.sqrt(np.mean(err_3d[mask] ** 2)))


def main():
    bb_base = os.path.join(ROOT, "outputs", "blackbox_logs")
    stereo_dir = find_latest_run(bb_base, "euroc_stereo_imu")
    mono_dir   = find_latest_run(bb_base, "euroc_mono_imu")

    sum_st = load_summary_json(os.path.join(stereo_dir, "summary.json"))
    sum_mo = load_summary_json(os.path.join(mono_dir, "summary.json"))

    st = load_frames_csv(os.path.join(stereo_dir, "frames.csv"))
    mo = load_frames_csv(os.path.join(mono_dir, "frames.csv"))
    raw_gt = load_raw_euroc_gt(RAW_GT_CSV)

    # Filter frames that have ground truth
    m_st = st["has_gt"] > 0.5
    m_mo = mo["has_gt"] > 0.5

    t0_ref = float(min(st["timestamp_s"][m_st][0], mo["timestamp_s"][m_mo][0]))
    gt_rel_t = raw_gt["ts"] - t0_ref
    st_rel_t = st["timestamp_s"][m_st] - t0_ref
    mo_rel_t = mo["timestamp_s"][m_mo] - t0_ref

    st_pos = np.column_stack([st["est_px_m"][m_st], st["est_py_m"][m_st], st["est_pz_m"][m_st]])
    mo_pos = np.column_stack([mo["est_px_m"][m_mo], mo["est_py_m"][m_mo], mo["est_pz_m"][m_mo]])
    st_gt  = np.column_stack([st["gt_px_m"][m_st],  st["gt_py_m"][m_st],  st["gt_pz_m"][m_st]])
    mo_gt  = np.column_stack([mo["gt_px_m"][m_mo],  mo["gt_py_m"][m_mo],  mo["gt_pz_m"][m_mo]])

    st_se3_pos, st_se3_err, _ = umeyama_align(st_pos, st_gt, with_scale=False)
    mo_se3_pos, mo_se3_err, _ = umeyama_align(mo_pos, mo_gt, with_scale=False)
    _, st_sim3_err, st_scale  = umeyama_align(st_pos, st_gt, with_scale=True)
    _, mo_sim3_err, mo_scale  = umeyama_align(mo_pos, mo_gt, with_scale=True)

    # Dynamic 3-phase breakdown over actual flight span [0, t_end]
    t_end = float(max(st_rel_t[-1], mo_rel_t[-1]))
    t1 = round(t_end / 3.0, 1)
    t2 = round(2.0 * t_end / 3.0, 1)
    phases = [
        (f"Phase 1 (0~{t1:.1f}s: 起步与低视差收敛期)", 0.0, t1),
        (f"Phase 2 ({t1:.1f}~{t2:.1f}s: 连续三维机动期)", t1, t2),
        (f"Phase 3 ({t2:.1f}~{t_end:.1f}s: 后段转向与返程期)", t2, t_end + 0.5),
    ]

    phase_stats = []
    for name, a, b in phases:
        phase_stats.append({
            "phase": name,
            "stereo_raw_rmse_m": compute_phase_rmse(st_rel_t, st["err_3d_m"][m_st], a, b),
            "mono_raw_rmse_m":   compute_phase_rmse(mo_rel_t, mo["err_3d_m"][m_mo], a, b),
            "stereo_se3_rmse_m": compute_phase_rmse(st_rel_t, st_se3_err, a, b),
            "mono_se3_rmse_m":   compute_phase_rmse(mo_rel_t, mo_se3_err, a, b),
        })

    # Per-axis RMSE (raw direct in G frame)
    st_axis_rmse = np.sqrt(np.mean((st_pos - st_gt) ** 2, axis=0))
    mo_axis_rmse = np.sqrt(np.mean((mo_pos - mo_gt) ** 2, axis=0))

    # Build 6-panel figure
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), dpi=140)
    fig.patch.set_facecolor("#14171d")
    for ax in axes.ravel():
        ax.set_facecolor("#1c2029")
        ax.tick_params(colors="#cfd6e2", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#394152")
        ax.grid(True, color="#2b3240", linestyle="--", linewidth=0.6, alpha=0.8)

    # 1. Top-Down X-Y Trajectory (Raw Direct in Global Frame G)
    ax = axes[0, 0]
    mask_gt_win = (raw_gt["ts"] >= st["timestamp_s"][m_st][0]) & (raw_gt["ts"] <= st["timestamp_s"][m_st][-1])
    ax.plot(raw_gt["pos"][mask_gt_win, 0], raw_gt["pos"][mask_gt_win, 1],
            "--", color="#ffffff", lw=1.8, label="Ground Truth (Leica/Vicon)")
    ax.plot(st_pos[:, 0], st_pos[:, 1], "-", color="#2ee59d", lw=2.0,
            label=f"Stereo+IMU (RMSE={sum_st['raw_ate_rmse_m']*100:.1f}cm)")
    ax.plot(mo_pos[:, 0], mo_pos[:, 1], "-", color="#ff6b6b", lw=1.6, alpha=0.9,
            label=f"Mono+IMU (RMSE={sum_mo['raw_ate_rmse_m']*100:.1f}cm)")
    ax.set_title("1. Top-Down Trajectory (Global X-Y, Direct)", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("X (m)", color="#cfd6e2")
    ax.set_ylabel("Y (m)", color="#cfd6e2")
    ax.legend(facecolor="#232834", edgecolor="#454f63", labelcolor="#f0f4f8", fontsize=8.5)
    ax.axis("equal")

    # 2. SE(3)-Aligned X-Y Trajectory
    ax = axes[0, 1]
    ax.plot(st_gt[:, 0], st_gt[:, 1], "--", color="#ffffff", lw=1.8, label="Ground Truth")
    ax.plot(st_se3_pos[:, 0], st_se3_pos[:, 1], "-", color="#2ee59d", lw=2.0,
            label=f"Stereo SE(3) (RMSE={sum_st['se3_ate_rmse_m']*100:.1f}cm, s={st_scale:.3f})")
    ax.plot(mo_se3_pos[:, 0], mo_se3_pos[:, 1], "-", color="#ffa94d", lw=1.6, alpha=0.9,
            label=f"Mono SE(3) (RMSE={sum_mo['se3_ate_rmse_m']*100:.1f}cm, s={mo_scale:.3f})")
    ax.set_title("2. SE(3)-Aligned Trajectory & Scale Check", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("X (m)", color="#cfd6e2")
    ax.set_ylabel("Y (m)", color="#cfd6e2")
    ax.legend(facecolor="#232834", edgecolor="#454f63", labelcolor="#f0f4f8", fontsize=8.5)
    ax.axis("equal")

    # 3. Height Z(t) & Forward X(t) vs Ground Truth
    ax = axes[0, 2]
    ax.plot(gt_rel_t[mask_gt_win], raw_gt["pos"][mask_gt_win, 2], "--", color="#ffffff", lw=1.8, label="GT Z (Height)")
    ax.plot(st_rel_t, st_pos[:, 2], "-", color="#2ee59d", lw=1.8, label="Stereo+IMU Z")
    ax.plot(mo_rel_t, mo_pos[:, 2], "-", color="#ff6b6b", lw=1.5, label="Mono+IMU Z")
    ax.set_title("3. Altitude Z(t) vs Ground Truth (Hover & Flight)", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#cfd6e2")
    ax.set_ylabel("Altitude Z (m)", color="#cfd6e2")
    ax.legend(facecolor="#232834", edgecolor="#454f63", labelcolor="#f0f4f8", fontsize=8.5)

    # 4. 3D Position Error ||p_est - p_gt|| over Time
    ax = axes[1, 0]
    ax.plot(st_rel_t, st["err_3d_m"][m_st] * 100.0, "-", color="#2ee59d", lw=1.8, label="Stereo+IMU 3D Error (cm)")
    ax.plot(mo_rel_t, mo["err_3d_m"][m_mo] * 100.0, "-", color="#ff6b6b", lw=1.6, label="Mono+IMU 3D Error (cm)")
    ax.set_yscale("log")
    ax.set_title("4. 3D Position Error vs Time (Log Scale, cm)", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#cfd6e2")
    ax.set_ylabel("||p_est - p_gt|| (cm, log)", color="#cfd6e2")
    ax.legend(facecolor="#232834", edgecolor="#454f63", labelcolor="#f0f4f8", fontsize=8.5)

    # 5. 3D Attitude Error (SO(3) Geodesic Deg) & Speed Tracking
    ax = axes[1, 1]
    ax.plot(st_rel_t, st["err_rot_deg"][m_st], "-", color="#4dabf7", lw=1.7,
            label=f"Stereo Attitude Err (RMSE={sum_st['rot_rmse_deg']:.2f} deg)")
    ax.plot(mo_rel_t, mo["err_rot_deg"][m_mo], "-", color="#ff8787", lw=1.5, alpha=0.9,
            label=f"Mono Attitude Err (RMSE={sum_mo['rot_rmse_deg']:.2f} deg)")
    ax.set_title("5. 3D Attitude Geodesic Error vs Ground Truth", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#cfd6e2")
    ax.set_ylabel("SO(3) Rotation Error (deg)", color="#cfd6e2")
    ax.legend(facecolor="#232834", edgecolor="#454f63", labelcolor="#f0f4f8", fontsize=8.5)

    # 6. Filter 1-Sigma Uncertainty (pos_std_m) & Per-Frame Compute Latency (ms)
    ax = axes[1, 2]
    ax.plot(st_rel_t, st["proc_ms"][m_st], "-", color="#63e6be", lw=1.2, alpha=0.85,
            label=f"Stereo Frame Time (Mean={sum_st['proc_mean_ms']:.1f}ms / {sum_st['avg_fps']:.1f}FPS)")
    ax.plot(mo_rel_t, mo["proc_ms"][m_mo], "-", color="#ffd43b", lw=1.2, alpha=0.85,
            label=f"Mono Frame Time (Mean={sum_mo['proc_mean_ms']:.1f}ms / {sum_mo['avg_fps']:.1f}FPS)")
    ax.axhline(33.3, color="#ff6b6b", ls="--", lw=1.0, label="30 FPS Real-Time Budget (33.3ms)")
    ax.set_title("6. Native Windows C++ Per-Frame Latency (ms)", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#cfd6e2")
    ax.set_ylabel("Compute Time (ms)", color="#cfd6e2")
    ax.legend(facecolor="#232834", edgecolor="#454f63", labelcolor="#f0f4f8", fontsize=8.0)

    fig.suptitle(
        f"OpenVINS EuRoC MH_01_easy Blackbox Comparison: Stereo+IMU vs Mono+IMU vs Raw Ground Truth ({int(sum_st['total_frames'])} Frames, {sum_st['gt_travel_m']:.1f}m Flight)",
        color="#ffffff", fontsize=13.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])

    out_png = os.path.join(bb_base, "stereo_vs_mono_vs_gt.png")
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    if os.path.isdir(ARTIFACT_DIR):
        shutil.copy2(out_png, os.path.join(ARTIFACT_DIR, "stereo_vs_mono_vs_gt.png"))

    comparison_data = {
        "stereo_run_dir": stereo_dir,
        "mono_run_dir": mono_dir,
        "plot_path": out_png,
        "stereo_summary": sum_st,
        "mono_summary": sum_mo,
        "stereo_axis_rmse_m": st_axis_rmse.tolist(),
        "mono_axis_rmse_m": mo_axis_rmse.tolist(),
        "phase_breakdown": phase_stats,
    }
    out_json = os.path.join(bb_base, "comparison_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(comparison_data, fj, indent=2, ensure_ascii=False)

    print("=== BLACKBOX COMPARISON COMPLETE ===")
    print(f"Stereo Blackbox : {stereo_dir}")
    print(f"Mono Blackbox   : {mono_dir}")
    print(f"Plot Saved      : {out_png}")
    print(json.dumps({
        "stereo_raw_ate_cm": round(sum_st["raw_ate_rmse_m"] * 100, 2),
        "mono_raw_ate_cm":   round(sum_mo["raw_ate_rmse_m"] * 100, 2),
        "stereo_se3_ate_cm": round(sum_st["se3_ate_rmse_m"] * 100, 2),
        "mono_se3_ate_cm":   round(sum_mo["se3_ate_rmse_m"] * 100, 2),
        "stereo_sim3_ate_cm": round(sum_st["sim3_ate_rmse_m"] * 100, 2),
        "mono_sim3_ate_cm":   round(sum_mo["sim3_ate_rmse_m"] * 100, 2),
        "stereo_scale": round(sum_st["sim3_scale_factor"], 4),
        "mono_scale":   round(sum_mo["sim3_scale_factor"], 4),
        "stereo_rot_deg": round(sum_st["rot_rmse_deg"], 3),
        "mono_rot_deg":   round(sum_mo["rot_rmse_deg"], 3),
        "stereo_vel_mps": round(sum_st["vel_rmse_mps"], 4),
        "mono_vel_mps":   round(sum_mo["vel_rmse_mps"], 4),
        "stereo_fps": sum_st["avg_fps"],
        "mono_fps":   sum_mo["avg_fps"],
        "phases": phase_stats,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
