# -*- coding: utf-8 -*-
import re
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if not (root / "ov_msckf").exists():
    root = Path(__file__).resolve().parent

cpp_path = root / "ov_msckf" / "src" / "run_openvins_win.cpp"
if cpp_path.exists():
    txt = cpp_path.read_text(encoding="utf-8")
    orig = txt

    # 1) Enable stereo anchor reloc
    if "params.enable_stereo_anchor_reloc" not in txt and "params.enable_rot_jump_guard = true;" in txt:
        txt = txt.replace(
            "params.enable_rot_jump_guard = true;",
            "params.enable_rot_jump_guard = true;\n    params.enable_stereo_anchor_reloc = use_stereo;",
            1,
        )

    # 2) Tight RANSAC (1.0 px) + tight dual IMU bias RW (sigma_wb=1.2e-5, sigma_ab=2.0e-4)
    txt = re.sub(r"params\.klt_ransac_thresh_px\s*=\s*[0-9.]+;", "params.klt_ransac_thresh_px = 1.0;", txt)
    txt = re.sub(r"params\.imu_noises\.sigma_wb\s*=\s*[0-9.eE+-]+;", "params.imu_noises.sigma_wb = 1.2000e-5;", txt)
    txt = re.sub(r"params\.imu_noises\.sigma_ab\s*=\s*[0-9.eE+-]+;", "params.imu_noises.sigma_ab = 2.0000e-4;", txt)

    # 3) Restore online calib_camimu_dt convergence for UVC rolling-shutter + USB grab offset (+7..+11ms)
    txt = re.sub(
        r"params\.state_options\.do_calib_camera_timeoffset\s*=\s*!params\.has_offline_camimu_dt;\s*if\s*\(params\.has_offline_camimu_dt\)\s*\{[^}]*\}",
        "params.state_options.do_calib_camera_timeoffset = true;\n"
        "    params.calib_dt_min_sec = -0.045;\n"
        "    params.calib_dt_max_sec =  0.035;",
        txt,
    )
    txt = re.sub(r"params\.zupt_options\.max_gravity_err_mps2\s*=\s*[0-9.]+;", "params.zupt_options.max_gravity_err_mps2    = 0.62;", txt)

    if txt != orig:
        cpp_path.write_text(txt, encoding="utf-8")
        print("[Patch] Updated ov_msckf/src/run_openvins_win.cpp (online calib_dt + tight dual bias RW + 1.0px RANSAC).")
    else:
        print("[Patch] ov_msckf/src/run_openvins_win.cpp already up-to-date.")
else:
    print(f"[WARN] Could not locate {cpp_path}")
