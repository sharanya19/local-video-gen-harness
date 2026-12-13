# Generic Video Smoothing & Overlay Harness (`harness/`)

## Overview
Config-driven, scalable Python package that turns any raw 3D video (or keyframe manifest) into a smooth, human-like video by overlapping **Track A (GPU WanGP diffusion)** with **Track B (CPU feathered region masks, crisp text/UI overlays, and captions)**, followed by deterministic FFmpeg composition.

## Interface
- `[schema.py:ProjectConfig]` / `[schema.py:ShotConfig]` / `[schema.py:OverlayRegion]` / `[schema.py:WanGPConfig]` / `[schema.py:AudioConfig]` — Typed dataclasses defining any project/episode manifest (`project.json`).
- `[schema.py:next_wan_frame_count]` — Computes the smallest Wan 2.2 valid frame count (`4k + 1`) `>= max(n_frames, minimum)`.
- `[schema.py:load_project]` / `[schema.py:validate_project]` — Loads JSON configs and validates geometry, character references, Wan 2.2 `4k + 1` rules, overlay bounds, and asset paths.
- `[ingest.py:ingest_raw_video]` — Splits any raw 3D `.mp4` via explicit `--splits` or FFmpeg `detect_scene_cuts`, extracts per-shot PNG anchor frames, and emits a ready-to-edit `project.json`.
- `[smooth_gpu.py:write_wangp_queue]` / `[smooth_gpu.py:run_wangp_queue]` — Track A (GPU): composes consistent `style_bible` + `characters` + `motion_prompt` tasks, skips `canonical` shots, supports `shot_filter` and `seed_offset` for surgical re-renders, redirects all caches to `F:\Wan2GP\.cache`, and executes `wgp.py --process`.
- `[graphics_cpu.py:write_feathered_mask]` / `[graphics_cpu.py:prepare_graphics_assets]` — Track B (CPU): generates grayscale feathered alpha masks for arbitrary `[x0, y0, x1, y1, feather]` overlay boxes and stages caption files concurrently with Track A.
- `[compositor.py:compose_project]` / `[compositor.py:probe_frame_count]` — Normalizes every shot to `width×height` @ `fps` (`libx264`, `yuv420p`), composites feathered overlays or `canonical` sources, asserts exact per-shot frame counts via `ffprobe`, muxes optional audio, and writes `<project_id>_clean.mp4` + optional `<project_id>_final.mp4`.
- `[qa.py:run_qa_audit]` / `[qa.py:build_contact_sheets]` / `[qa.py:build_face_eye_sheets]` / `[qa.py:analyze_eye_integrity]` / `[qa.py:analyze_lip_sync]` — Probes rendered video metadata via `ffprobe`, generates labeled per-shot contact sheets (`qa_sheet_XX.png`) and zoomed anchor-compared face/eye/mouth strips (`qa_sheet_eyes_XX.png` with `SPEAK`/`SILENT` badges), audits eye integrity (iris symmetry, distortion/blur, color drift) and lip-sync alignment against voiceover/captions, and writes `qa_report.json`.
- `[pipeline.py:main]` — Unified CLI (`python -m harness.pipeline <ingest|plan|run|compose>`), overlapping Track A and Track B via `ThreadPoolExecutor(max_workers=2)`.

## Invariants
- `[schema.py:validate_project]` — Enforces unique `shot_id`s, `max_reserved_ram_fraction` in `[0.1, 0.7]`, `wan_video_length >= n_frames`, `(wan_video_length - 1) % 4 == 0`, valid character IDs, and overlay bounds within `0 <= x0 < x1 <= width` and `0 <= y0 < y1 <= height`.
- `[smooth_gpu.py:build_wangp_env]` — Always pins `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `GRADIO_TEMP_DIR`, `TMP`, `TEMP`, and `UV_CACHE_DIR` under `cfg.wangp.cache_root` (`F:\Wan2GP\.cache`).
- `[compositor.py:compose_project]` — Raises `RuntimeError` if any normalized shot's `probe_frame_count(dst)` differs from `shot.n_frames`.

## Side Effects
- `[ingest.py:ingest_raw_video]` — Writes extracted `anchors/shot_XX_anchor.png` frames and `<project_id>_project.json` under `out_dir`.
- `[smooth_gpu.py:run_wangp_queue]` — Creates cache subdirectories under `F:\Wan2GP\.cache`, writes queue JSON, and runs WanGP CLI subprocesses writing rendered `.mp4` clips to `shots_out_dir`.
- `[graphics_cpu.py:prepare_graphics_assets]` — Writes feathered mask PNGs under `work_dir/masks/` and copies optional caption files into `work_dir`.
- `[compositor.py:compose_project]` — Invokes `ffmpeg`/`ffprobe` subprocesses to write `normalized_shots/*_norm.mp4`, `concat_list.txt`, `<project_id>_video_only.mp4`, `<project_id>_clean.mp4`, and optional `<project_id>_final.mp4`.

## Verification
- Run: `F:\Wan2GP\env_uv\Scripts\ruff.exe check harness/ tests/ scripts/`
- Run: `F:\Wan2GP\env_uv\Scripts\python.exe -m unittest discover -s tests -v`
