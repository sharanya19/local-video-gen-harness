# local-video-gen Blueprint

## System Overview
Git-tracked standalone repository for local block-swapping 3D-to-human-like video smoothing and overlapping motion-graphics compositing powered by **WanGP** (`F:\Wan2GP`) on a 6 GB VRAM NVIDIA RTX 4050 Laptop GPU with 32 GB total RAM (~15.7 GB free under multitasking). Designed to scale cleanly across any video idea via JSON project manifests (`configs/`).

## Subdirectories & System Boundaries
- **harness**: [harness/README.md](./harness/README.md) — Generic, config-driven Python package (`ingest.py`, `schema.py`, `smooth_gpu.py`, `graphics_cpu.py`, `compositor.py`, `pipeline.py`) that overlaps GPU WanGP smoothing (Track A) with CPU feathered overlays/captions (Track B) and deterministic FFmpeg assembly.
- **scripts**: [scripts/README.md](./scripts/README.md) — Local WanGP launcher (`launch_wangp.ps1`) and original `ai-ep13` prototype scripts (`build_ep13_wangp_queue.py`, `assemble_ep13_recreation.py`).
- **configs**: [configs/example_project.json](./configs/example_project.json) — Reusable starter template for new 3D video projects.
- **docs**:
  - [docs/CONSISTENCY_GUIDELINES.md](./docs/CONSISTENCY_GUIDELINES.md) — Production rules for character identity lock, prompt discipline, zero-diffusion text/overlays, Wan 2.2 frame math, and low-RAM safety.
  - [docs/SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md](./docs/SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md) — Two-track overlapping pipeline architecture and open design choices.
  - [docs/RESOURCE_ANALYSIS_AND_SETUP.md](./docs/RESOURCE_ANALYSIS_AND_SETUP.md) — Hardware snapshot, live RAM/pagefile/disk analysis, and WanGP low-RAM/low-VRAM tuning guide.

## Global Invariants
- All virtual environments, model weights, and runtime caches (`HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `GRADIO_TEMP_DIR`, `TMP`, `TEMP`, `UV_CACHE_DIR`) must reside on `F:\Wan2GP` to protect `C:` and `D:`.
- Default launch parameters cap pinned ("reserved") RAM at 30% (`--perc-reserved-mem-max 0.30`) and use block-swapping (`--profile 4`, or `--profile 5` when free RAM drops below 10–12 GB).
- Readable text, UI monitors, and motion graphics are never left solely to 480p diffusion; they are composited cleanly at full target resolution over the AI-smoothed character layer with exact `probe_frame_count` verification.

## Global Side Effects
- Creates cache directories under `F:\Wan2GP\.cache` and writes rendered clips, masks, and assembled MP4s under `outputs/` (gitignored).
- Tracks source code, configs, tests, and EGM documentation in local Git (`main`).

## System Verification
- Run: `powershell -ExecutionPolicy Bypass -File .\scripts\launch_wangp.ps1 -DryRun`
- Run: `F:\Wan2GP\env_uv\Scripts\ruff.exe check harness/ tests/ scripts/`
- Run: `F:\Wan2GP\env_uv\Scripts\python.exe -m unittest discover -s tests -v`
