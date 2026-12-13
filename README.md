# local-video-gen Blueprint

## System Overview
Standalone workspace folder documenting, designing, and automating local block-swapping video generation via **WanGP** (`F:\Wan2GP`) on a 6 GB VRAM NVIDIA RTX 4050 Laptop GPU with 32 GB total RAM (~15.7 GB free under multitasking). Includes working prototype scripts that recreated `ai-ep13-gpt63-astra-skips-warnings` locally and the architectural design draft for a generalized **3D-to-Human-Like Video Smoothing & Overlapping Motion-Graphics Overlay Harness**.

## Subdirectories & System Boundaries
- **scripts**: [scripts/README.md](./scripts/README.md) — Local WanGP launcher (`launch_wangp.ps1`), I2V batch queue builder (`build_ep13_wangp_queue.py`), and frame-exact hybrid compositor/assembler (`assemble_ep13_recreation.py`).
- **docs**:
  - [docs/RESOURCE_ANALYSIS_AND_SETUP.md](./docs/RESOURCE_ANALYSIS_AND_SETUP.md) — Hardware snapshot, live RAM/pagefile/disk resource analysis, model-by-model memory budget table, and WanGP low-RAM/low-VRAM tuning guide.
  - [docs/SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md](./docs/SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md) — Architectural design draft for the two-track overlapping harness (Track A: GPU WanGP 3D-to-human-like smoothing; Track B: overlapped CPU motion graphics, crisp text cards, captions, and deterministic FFmpeg compositing).

## Global Invariants
- All virtual environments, model weights, and runtime caches (`HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `GRADIO_TEMP_DIR`, `TMP`, `TEMP`, `UV_CACHE_DIR`) must reside on `F:\Wan2GP` to protect `C:` (~15.4 GB free) and `D:` (~17.7 GB free, holds `pagefile.sys`).
- Default launch parameters cap pinned ("reserved") RAM at 30% (`--perc-reserved-mem-max 0.30`) and use block-swapping (`--profile 4`, or `--profile 5` when free RAM drops below 10–12 GB).
- Readable text, UI monitors, and motion graphics are never left solely to 480p diffusion; they are composited cleanly at full 1080p over the AI-smoothed character layer with frame-exact `probe_frame_count` verification.

## Global Side Effects
- Creates cache directories under `F:\Wan2GP\.cache` and mutates launcher process environment variables prior to invoking Python.
- Starts a local Gradio/WanGP HTTP server (default port `7860`) or runs headless WanGP CLI queues (`wgp.py --process`), writing rendered clips and assembled MP4s under `outputs/`.

## System Verification
- Run: `powershell -ExecutionPolicy Bypass -File .\scripts\launch_wangp.ps1 -DryRun`
- Run: `F:\Wan2GP\env_uv\Scripts\ruff.exe check .\scripts\build_ep13_wangp_queue.py .\scripts\assemble_ep13_recreation.py`
