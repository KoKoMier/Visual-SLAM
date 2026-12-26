#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Safely initialize and push Visual-SLAM-OpenVINS to GitHub:
  Repo:   https://github.com/KoKoMier/Visual-SLAM
  Branch: OpenVINS

Includes:
  - Full OpenVINS Windows/C++17 codebase, configs, tools, and .bat scripts
  - datasets/recorded/rec_20261220_104927_stereo_imu (+ latest_recording.txt)
  - datasets/recorded/rec_20261220_122056_stereo_imu
  - datasets/recorded/rec_20261226_163030_stereo_imu
  - datasets/EuRoC_MH_01_easy

Excludes:
  - All runtime logs & outputs/ (and untracks any previously tracked files in outputs/)
  - build_win/ and compiled binaries (.exe, .dll, .obj, .o, .a, .lib)
  - Unselected recordings (104751, 104840)
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_REMOTE_URL = "https://github.com/KoKoMier/Visual-SLAM"
TARGET_BRANCH = "OpenVINS"
DEFAULT_USER_NAME = "KoKoMier"
DEFAULT_USER_EMAIL = "1416372616@qq.com"

MAX_SINGLE_FILE_BYTES = 95 * 1024 * 1024   # 95 MB safety margin under GitHub 100 MB limit
MAX_CHUNK_BYTES = 180 * 1024 * 1024        # ~180 MB per push chunk to avoid network/proxy timeouts
MAX_CHUNK_FILES = 1800                     # Max files per commit/push chunk
ADD_ARGS_BATCH = 200                       # Max paths per `git add` call (safe for Win32 32k cmdline)


def ensure_git_on_path() -> str:
    # Prefer Git for Windows first so Git Credential Manager works seamlessly
    preferred_dirs = [
        r"C:\Program Files\Git\cmd",
        r"C:\Program Files\Git\bin",
        r"C:\Program Files (x86)\Git\cmd",
    ]
    for c in preferred_dirs:
        git_exe = os.path.join(c, "git.exe")
        if os.path.isfile(git_exe):
            os.environ["PATH"] = c + os.pathsep + os.environ.get("PATH", "")
            return git_exe

    git_bin = shutil.which("git")
    if git_bin:
        return git_bin

    msys_git = r"C:\msys64\usr\bin\git.exe"
    if os.path.isfile(msys_git):
        os.environ["PATH"] = r"C:\msys64\usr\bin" + os.pathsep + os.environ.get("PATH", "")
        return msys_git

    raise RuntimeError("未找到 git.exe，请确认已安装 Git for Windows。")


def run_git(repo_root: Path, args: list, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    cmd = ["git", *args]
    if capture:
        return subprocess.run(
            cmd,
            cwd=str(repo_root),
            check=check,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
        )
    return subprocess.run(cmd, cwd=str(repo_root), check=check)


def push_with_retry(repo_root: Path, branch: str, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        print(f"  -> 正在推送至 origin/{branch} (尝试 {attempt}/{retries})...", flush=True)
        res = run_git(repo_root, ["push", "-u", "origin", branch], check=False, capture=False)
        if res.returncode == 0:
            return
        if attempt < retries:
            wait_s = 4 * attempt
            print(f"  [WARN] 推送中断 (exit={res.returncode})，{wait_s} 秒后自动重试...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(
        f"推送至 origin/{branch} 失败，请检查网络连接或 GitHub 登录凭证后重新运行 upload_to_github.bat（已完成的分批提交会自动断点续传）。"
    )


def ensure_euroc_traversable(repo_root: Path) -> None:
    """If datasets/EuRoC_MH_01_easy/mav0 is a Windows directory symlink (SYMLINKD) that Git records
    as a single mode-120000 link instead of traversing files, convert it in-place to an NTFS Junction."""
    mav0 = repo_root / "datasets" / "EuRoC_MH_01_easy" / "mav0"
    if not mav0.exists():
        return
    res = run_git(repo_root, ["ls-files", "--others", "--exclude-standard", "datasets/EuRoC_MH_01_easy"], check=True)
    lines = [ln.strip().rstrip("/") for ln in res.stdout.splitlines() if ln.strip()]
    if lines == ["datasets/EuRoC_MH_01_easy/mav0"] and os.name == "nt":
        real_target = os.path.realpath(str(mav0))
        if os.path.isdir(real_target) and os.path.normcase(real_target) != os.path.normcase(str(mav0)):
            print(f"[Info] 检测到 EuRoC_MH_01_easy/mav0 为符号链接，正在转换为 NTFS 目录联接以上传真实数据文件 -> {real_target}")
            os.rmdir(str(mav0))
            mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(mav0), real_target], capture_output=True, text=True)
            if mk.returncode != 0:
                try:
                    os.symlink(real_target, str(mav0), target_is_directory=True)
                except OSError:
                    pass
                raise RuntimeError(f"创建 NTFS Junction 失败: {mk.stderr or mk.stdout}")


def stage_paths_batched(repo_root: Path, rel_paths: list) -> None:
    for i in range(0, len(rel_paths), ADD_ARGS_BATCH):
        sub = rel_paths[i : i + ADD_ARGS_BATCH]
        run_git(repo_root, ["add", "--all", "--", *sub], check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分批同步 Visual-SLAM-OpenVINS 代码与数据集至 GitHub")
    parser.add_argument("remote_url", nargs="?", default="", help="目标 GitHub 仓库地址")
    parser.add_argument("--branch", default=TARGET_BRANCH, help=f"目标分支名（默认: {TARGET_BRANCH}）")
    return parser.parse_args()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    branch = args.branch.strip() or TARGET_BRANCH

    git_bin = ensure_git_on_path()
    if not (repo_root / ".git").exists():
        print("[1/5] 正在初始化本地 Git 仓库...", flush=True)
        run_git(repo_root, ["init"], check=True)

    rem_res = run_git(repo_root, ["remote", "get-url", "origin"], check=False)
    existing_remote = rem_res.stdout.strip() if rem_res.returncode == 0 else ""
    remote_url = (
        args.remote_url.strip()
        or os.environ.get("GITHUB_REMOTE_URL", "").strip()
        or existing_remote
        or DEFAULT_REMOTE_URL
    )

    print("============================================================")
    print(f"[OpenVINS-GitHub] 工程目录 : {repo_root}")
    print(f"[OpenVINS-GitHub] Git 路径 : {git_bin}")
    print(f"[OpenVINS-GitHub] 目标仓库 : {remote_url} (分支: {branch})")
    print("============================================================", flush=True)

    if not existing_remote:
        run_git(repo_root, ["remote", "add", "origin", remote_url], check=True)
    elif args.remote_url.strip() and args.remote_url.strip() != existing_remote:
        run_git(repo_root, ["remote", "set-url", "origin", remote_url], check=True)

    # Configure git identity & large-push HTTP settings
    name_res = run_git(repo_root, ["config", "user.name"], check=False)
    if not name_res.stdout.strip():
        run_git(repo_root, ["config", "user.name", DEFAULT_USER_NAME], check=True)
    email_res = run_git(repo_root, ["config", "user.email"], check=False)
    if not email_res.stdout.strip():
        run_git(repo_root, ["config", "user.email", DEFAULT_USER_EMAIL], check=True)

    run_git(repo_root, ["config", "core.autocrlf", "false"], check=True)
    run_git(repo_root, ["config", "http.postBuffer", "524288000"], check=True)
    run_git(repo_root, ["config", "http.lowSpeedLimit", "1000"], check=True)
    run_git(repo_root, ["config", "http.lowSpeedTime", "300"], check=True)

    # Fetch remote branch so we fast-forward cleanly on top of existing history
    print(f"[2/5] 正在拉取远程分支 origin/{branch} 元数据...", flush=True)
    fetch_res = run_git(repo_root, ["fetch", "origin", branch], check=False, capture=False)
    has_remote_branch = (
        fetch_res.returncode == 0
        and run_git(repo_root, ["rev-parse", "--verify", f"refs/remotes/origin/{branch}"], check=False).returncode == 0
    )

    has_head = run_git(repo_root, ["rev-parse", "--verify", "HEAD"], check=False).returncode == 0
    if not has_head:
        if has_remote_branch:
            print(f"[2/5] 正在对齐本地基线至 origin/{branch}（保留本地所有文件）...", flush=True)
            run_git(repo_root, ["symbolic-ref", "HEAD", f"refs/heads/{branch}"], check=True)
            run_git(repo_root, ["update-ref", f"refs/heads/{branch}", f"refs/remotes/origin/{branch}"], check=True)
            run_git(repo_root, ["reset"], check=True)
        else:
            run_git(repo_root, ["checkout", "-B", branch], check=True)
    else:
        cur_br = run_git(repo_root, ["symbolic-ref", "--short", "HEAD"], check=False).stdout.strip()
        if cur_br != branch:
            run_git(repo_root, ["checkout", "-B", branch], check=True)

    ensure_euroc_traversable(repo_root)

    # Remove logs, build artifacts, and unselected recordings from Git index (never deletes local disk files)
    print("[3/5] 正在确保所有运行日志 (outputs/)、编译产物 (build_win/) 与未选录制包从 Git 索引中排除...", flush=True)
    run_git(
        repo_root,
        [
            "rm", "-r", "--cached", "--ignore-unmatch",
            "outputs",
            "build_win",
            "datasets/recorded/rec_20261220_104751_stereo_imu",
            "datasets/recorded/rec_20261220_104840_stereo_imu",
        ],
        check=False,
    )

    # Pre-flight verification: ensure zero outputs/ logs and zero >95MB single files
    cand_res = run_git(repo_root, ["ls-files", "--cached", "--others", "--exclude-standard"], check=True)
    all_candidates = [ln.strip() for ln in cand_res.stdout.splitlines() if ln.strip()]
    oversized = []
    leaked_logs = []
    for rel in all_candidates:
        norm = rel.replace("\\", "/")
        if norm.startswith("outputs/") or norm.startswith("build_win/") or norm.endswith(".log"):
            leaked_logs.append(norm)
        full_p = repo_root / rel
        if full_p.is_file():
            sz = full_p.stat().st_size
            if sz > MAX_SINGLE_FILE_BYTES:
                oversized.append((norm, sz / (1024 * 1024)))

    if leaked_logs:
        raise RuntimeError(f"检测到日志文件未被排除，已中止上传: {leaked_logs[:5]}")
    if oversized:
        msg = ", ".join(f"{p} ({mb:.1f} MB)" for p, mb in oversized[:5])
        raise RuntimeError(f"检测到超过 GitHub 100MB 限制的单文件: {msg}")

    # Step 4A: Push any previously committed but unpushed local commits first
    if has_remote_branch and run_git(repo_root, ["rev-parse", "--verify", "HEAD"], check=False).returncode == 0:
        local_sha = run_git(repo_root, ["rev-parse", "HEAD"]).stdout.strip()
        remote_sha = run_git(repo_root, ["rev-parse", f"refs/remotes/origin/{branch}"]).stdout.strip()
        if local_sha != remote_sha:
            print("[4/5] 检测到本地存在待推送提交，先完成续传...", flush=True)
            push_with_retry(repo_root, branch)

    # Step 4B: Commit & push codebase (every top-level item outside datasets/outputs/build_win, including deleted entries)
    print("[4/5] 阶段 1：提交并推送核心源码、脚本配置与 .gitignore（不含日志）...", flush=True)
    excluded_roots = {".git", "datasets", "outputs", "build_win", "build", "Build", "cmake-build-debug"}
    entry_set = {p.name for p in repo_root.iterdir() if p.name not in excluded_roots}
    del_res = run_git(repo_root, ["ls-files", "--deleted"], check=True)
    for ln in del_res.stdout.splitlines():
        top = ln.strip().replace("\\", "/").split("/", 1)[0]
        if top and top not in excluded_roots:
            entry_set.add(top)
    code_entries = sorted(entry_set)
    if code_entries:
        stage_paths_batched(repo_root, code_entries)
    if run_git(repo_root, ["diff", "--cached", "--quiet"], check=False).returncode != 0:
        run_git(
            repo_root,
            [
                "commit",
                "-m",
                "perf(win-vio): optimize real-time latency, smooth post-blind/reloc steps, fix GT-init cov & COM6 scripts",
            ],
            check=True,
            capture=False,
        )
        push_with_retry(repo_root, branch)
    else:
        print("  -> 核心源码已是最新状态，无需重复提交。", flush=True)

    # Step 4C: Commit & push datasets in safe ~180MB chunks
    dataset_groups = [
        (
            "rec_20261220_104927_stereo_imu",
            ["datasets/recorded/latest_recording.txt", "datasets/recorded/rec_20261220_104927_stereo_imu"],
        ),
        (
            "rec_20261220_122056_stereo_imu",
            ["datasets/recorded/rec_20261220_122056_stereo_imu"],
        ),
        (
            "rec_20261226_163030_stereo_imu",
            ["datasets/recorded/rec_20261226_163030_stereo_imu"],
        ),
        (
            "EuRoC_MH_01_easy",
            ["datasets/EuRoC_MH_01_easy"],
        ),
    ]

    for label, target_paths in dataset_groups:
        existing_targets = [tp for tp in target_paths if (repo_root / tp).exists()]
        if not existing_targets:
            print(f"  [WARN] 未找到数据集路径 {target_paths}，跳过。", flush=True)
            continue

        pending_set = []
        seen = set()
        for flag in (["--others", "--exclude-standard"], ["--modified"], ["--deleted"]):
            r = run_git(repo_root, ["ls-files", *flag, "--", *existing_targets], check=True)
            for ln in r.stdout.splitlines():
                p_str = ln.strip()
                if p_str and p_str not in seen:
                    seen.add(p_str)
                    pending_set.append(p_str)

        if not pending_set:
            print(f"[4/5] 数据集 {label} 已全部同步在仓库中。", flush=True)
            continue

        chunks = []
        cur_chunk = []
        cur_bytes = 0
        total_bytes = 0
        for rel in pending_set:
            fp = repo_root / rel
            sz = fp.stat().st_size if fp.is_file() else 0
            total_bytes += sz
            if cur_chunk and (cur_bytes + sz > MAX_CHUNK_BYTES or len(cur_chunk) >= MAX_CHUNK_FILES):
                chunks.append((cur_chunk, cur_bytes))
                cur_chunk = []
                cur_bytes = 0
            cur_chunk.append(rel)
            cur_bytes += sz
        if cur_chunk:
            chunks.append((cur_chunk, cur_bytes))

        print(
            f"[4/5] 正在分批上传数据集 {label}：共 {len(pending_set)} 个文件 "
            f"({total_bytes / (1024 * 1024):.1f} MB)，分为 {len(chunks)} 批...",
            flush=True,
        )

        for idx, (chunk_files, chunk_sz) in enumerate(chunks, start=1):
            mb = chunk_sz / (1024 * 1024)
            print(f"  -> [{label} 第 {idx}/{len(chunks)} 批] 暂存 {len(chunk_files)} 个文件 ({mb:.1f} MB)...", flush=True)
            stage_paths_batched(repo_root, chunk_files)
            if run_git(repo_root, ["diff", "--cached", "--quiet"], check=False).returncode != 0:
                part_suffix = f" (part {idx}/{len(chunks)})" if len(chunks) > 1 else ""
                run_git(
                    repo_root,
                    ["commit", "-m", f"data({label}): upload dataset files{part_suffix}"],
                    check=True,
                    capture=False,
                )
                push_with_retry(repo_root, branch)

    tracked_outputs = run_git(repo_root, ["ls-files", "outputs"], check=True).stdout.strip()
    head_sha = run_git(repo_root, ["rev-parse", "--short", "HEAD"], check=True).stdout.strip()
    print("============================================================")
    print("[5/5] 全部上传完成！")
    print(f"  - 远程地址 : {remote_url} (branch: {branch})")
    print(f"  - 最新提交 : {head_sha}")
    print(f"  - 日志校验 : outputs/ 跟踪文件数 = {0 if not tracked_outputs else len(tracked_outputs.splitlines())}")
    print("============================================================", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
