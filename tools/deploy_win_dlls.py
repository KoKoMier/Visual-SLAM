# -*- coding: utf-8 -*-
import re
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent.parent
exe_dir = root / "build_win" / "ov_msckf"
exe_path = exe_dir / "run_openvins_win.exe"
bin_dir = Path(r"C:\msys64\ucrt64\bin")
objdump = bin_dir / "objdump.exe"

if exe_path.exists() and bin_dir.exists() and objdump.exists():
    queue = [exe_path]
    copied_plugins = 0

    # 1. Locate & deploy Qt6/Qt5 platform plugins (platforms/qwindows.dll + styles + imageformats)
    qwin_cands = [
        Path(r"C:\msys64\ucrt64\share\qt6\plugins\platforms\qwindows.dll"),
        Path(r"C:\msys64\ucrt64\lib\qt6\plugins\platforms\qwindows.dll"),
        Path(r"C:\msys64\ucrt64\share\qt5\plugins\platforms\qwindows.dll"),
        Path(r"C:\msys64\ucrt64\lib\qt5\plugins\platforms\qwindows.dll"),
    ]
    qwin = next((p for p in qwin_cands if p.exists()), None)
    if qwin is None and Path(r"C:\msys64\ucrt64").exists():
        for sub in ("share", "lib", "plugins"):
            sp = Path(r"C:\msys64\ucrt64") / sub
            if sp.exists():
                found = list(sp.rglob("qwindows.dll"))
                if found:
                    qwin = found[0]
                    break

    if qwin is not None and qwin.exists():
        plugins_root = qwin.parent.parent
        for cat in ("platforms", "styles", "imageformats"):
            src_cat = plugins_root / cat
            if not src_cat.exists():
                continue
            dst_cat = exe_dir / cat
            dst_cat.mkdir(parents=True, exist_ok=True)
            for p_dll in src_cat.glob("*.dll"):
                dst_p = dst_cat / p_dll.name
                if not dst_p.exists() or dst_p.stat().st_size != p_dll.stat().st_size:
                    shutil.copy2(p_dll, dst_p)
                    copied_plugins += 1
                queue.append(p_dll)

        # Write local qt.conf pointing straight to exe_dir (where platforms/qwindows.dll now lives!)
        (exe_dir / "qt.conf").write_text("[Paths]\nPlugins = .\n", encoding="utf-8")

    # 2. Recursively copy all required runtime DLLs for run_openvins_win.exe AND Qt plugins
    visited = set()
    copied = 0
    while queue:
        target = queue.pop()
        key = str(target).lower()
        if key in visited:
            continue
        visited.add(key)
        try:
            out = subprocess.check_output(
                [str(objdump), "-p", str(target)],
                stderr=subprocess.DEVNULL,
                text=True,
                errors="ignore",
            )
        except Exception:
            continue
        for dll_name in re.findall(r"DLL Name:\s*(\S+\.dll)", out, flags=re.IGNORECASE):
            src = bin_dir / dll_name
            if not src.exists():
                matches = list(bin_dir.glob(dll_name))
                if not matches:
                    continue
                src = matches[0]
            dst = exe_dir / src.name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
                copied += 1
            if str(src).lower() not in visited:
                queue.append(src)

    if copied > 0 or copied_plugins > 0:
        print(f"[DLL-Deploy] Deployed {copied} DLLs + {copied_plugins} Qt platform/style plugins -> {exe_dir}")
