# WanGP Local Launcher & Recreation Scripts

## Overview
Provides PowerShell and Python automation for running local WanGP video generation on `F:\Wan2GP` (with all caches redirected off `C:`/`D:` and bounded pinned RAM), building validated `ti2v_2_2_fastwan` I2V batch queues from canonical keyframes, and assembling frame-exact 1080×1920 shorts with hybrid canonical monitor/hook compositing, audio muxing, and burned-in captions.

## Interface
- `[launch_wangp.ps1:-Profile]` — `[string]` parameter (`ValidateSet`: `"0"`, `"1"`, `"2"`, `"3"`, `"3.5"`, `"4"`, `"4.5"`, `"5"`; default `"4"`).
- `[launch_wangp.ps1:-MaxReservedRamFraction]` — `[double]` parameter (`ValidateRange`: `0.1..0.7`; default `0.30`).
- `[launch_wangp.ps1:-Attention]` — `[string]` parameter (`ValidateSet`: `"auto"`, `"sdpa"`, `"flash"`, `"sage"`, `"sage2"`; default `"auto"`).
- `[launch_wangp.ps1:-ServerPort]` — `[int]` parameter (default `7860`).
- `[launch_wangp.ps1:-Listen]` / `[launch_wangp.ps1:-DryRun]` — `[switch]` parameters.
- `[launch_wangp.ps1:Get-AvailableRamGB]` — Returns free physical RAM in GB rounded to 2 decimal places via `Win32_OperatingSystem`.
- `[launch_wangp.ps1:Initialize-CacheDirectories]` — Ensures cache subdirectories exist under `[string]$Root`.
- `[build_ep13_wangp_queue.py:build_task]` — `build_task(spec: dict, resolution: str) -> dict` building a WanGP `ti2v_2_2_fastwan` I2V queue entry (`image_prompt_type: "S"`).
- `[build_ep13_wangp_queue.py:validate_specs_against_plan]` — `validate_specs_against_plan(specs: list[dict]) -> None` validating shot existence and Wan 2.2 frame-count rules against `BLENDER_SHOT_PLAN`.
- `[build_ep13_wangp_queue.py:main]` — CLI entrypoint accepting `[build_ep13_wangp_queue.py:--mode]` (`pilot` | `full`, default `full`), `[build_ep13_wangp_queue.py:--shots]` (`nargs="+"`, overrides `--mode`), `[build_ep13_wangp_queue.py:--resolution]` (default `"480x832"`), and `[build_ep13_wangp_queue.py:--out]`.
- `[assemble_ep13_recreation.py:run_cmd]` — `run_cmd(cmd: list[str], cwd: Path | None = None) -> None` subprocess runner.
- `[assemble_ep13_recreation.py:probe_frame_count]` — `probe_frame_count(video_path: Path) -> int` returning exact frame count via `ffprobe`.
- `[assemble_ep13_recreation.py:write_monitor_mask]` — `write_monitor_mask(mask_path: Path, width: int = 1080, height: int = 1920) -> Path` writing a feathered alpha mask for `MONITOR_SHOT_IDS`.
- `[assemble_ep13_recreation.py:find_shot_clip]` — `find_shot_clip(shots_dir: Path, shot_id: str) -> Path` locating the newest rendered `.mp4` matching `shot_id`.
- `[assemble_ep13_recreation.py:main]` — CLI entrypoint accepting `[assemble_ep13_recreation.py:--shots-dir]`, `[assemble_ep13_recreation.py:--out-dir]`, `[assemble_ep13_recreation.py:--hybrid-hook]` / `[assemble_ep13_recreation.py:--no-hybrid-hook]` (default `True`), and `[assemble_ep13_recreation.py:--hybrid-monitors]` / `[assemble_ep13_recreation.py:--no-hybrid-monitors]` (default `True`).

## Invariants
- `[launch_wangp.ps1:Set-StrictMode]` — Enforces `StrictMode Latest` and `$ErrorActionPreference = "Stop"`; throws if `F:\Wan2GP\env_uv\Scripts\python.exe` or `F:\Wan2GP\wgp.py` is missing.
- `[launch_wangp.ps1:$MaxReservedRamFraction]` — Bounded to `[0.1, 0.7]` and serialized with `CultureInfo::InvariantCulture`; `--attention` is omitted when `$Attention` is `"auto"`.
- `[build_ep13_wangp_queue.py:build_task]` — Requires each canonical keyframe (`QA_GATE1_DIR / spec["keyframe"]`) to exist on disk (`FileNotFoundError` otherwise).
- `[build_ep13_wangp_queue.py:validate_specs_against_plan]` — Requires `BLENDER_SHOT_PLAN` to exist, every selected `shot_id` to exist in the plan, `video_length >= (end_frame - start_frame + 1)`, and `(video_length - 1) % 4 == 0` (Wan 2.2 `4k+1` rule).
- `[build_ep13_wangp_queue.py:main]` — Raises `ValueError` if any `--shots` entry is absent from `SHOT_SPECS`; `--mode "pilot"` selects only `SHOT_SPECS[1]`.
- `[assemble_ep13_recreation.py:write_monitor_mask]` — Alpha mask is opaque inside `x=[104..976], y=[114..634]` with an 8 px linear feather to 0 at edges so hosts' heads (`y >= 648`) are never clipped.
- `[assemble_ep13_recreation.py:find_shot_clip]` — Picks newest `.mp4` by `st_mtime` whose stem contains `shot_id`; raises `FileNotFoundError` if none exist.
- `[assemble_ep13_recreation.py:main]` — Encodes every normalized shot at `1080x1920`, `24fps`, `yuv420p` (`libx264`, `-preset medium`, `-crf 18`) and asserts `probe_frame_count(dst) == end_frame - start_frame + 1` (raises `RuntimeError` on mismatch).

## Side Effects
- `[launch_wangp.ps1:Initialize-CacheDirectories]` — Creates missing `huggingface`, `torch`, `triton`, `gradio`, `tmp`, and `uv` directories under `F:\Wan2GP\.cache` and mutates process cache environment variables (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `GRADIO_TEMP_DIR`, `TMP`, `TEMP`, `UV_CACHE_DIR`).
- `[launch_wangp.ps1:Write-Warning]` — Logs free RAM, low-RAM warnings (`< 10.0 GB`) or tips (`< 14.0 GB` with Profile `"4"`), and launch command; when `-DryRun` is not set, runs `python.exe wgp.py` inside `F:\Wan2GP` via `Push-Location`/`Pop-Location`.
- `[build_ep13_wangp_queue.py:main]` — Creates parent directories for `--out`, reads `BLENDER_SHOT_PLAN` and `QA_GATE1_DIR` files, and writes the formatted WanGP JSON queue file.
- `[assemble_ep13_recreation.py:main]` — Creates `normalized_shots/` under `--out-dir`, writes `monitor_mask.png` (when `--hybrid-monitors` is enabled), invokes `ffmpeg`/`ffprobe` to produce `{shot_id}_norm.mp4`, `concat_list.txt`, `ep13_video_only.mp4`, `ai-ep13-gpt63-astra-recreation_clean.mp4`, local `captions.ass` copy, and hardsubbed `ai-ep13-gpt63-astra-recreation_final.mp4`.

## Verification
- Run: `powershell -ExecutionPolicy Bypass -File .\scripts\launch_wangp.ps1 -DryRun`
- Run: `F:\Wan2GP\env_uv\Scripts\ruff.exe check .\scripts\build_ep13_wangp_queue.py .\scripts\assemble_ep13_recreation.py`
