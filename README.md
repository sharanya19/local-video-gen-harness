# local-video-gen Blueprint

## System Overview
Git-tracked standalone repository for local block-swapping 3D-to-human-like video smoothing, overlapping motion-graphics compositing, and automated adversarial QA powered by **WanGP** (configurable via `WANGP_ROOT`, defaulting to `F:\Wan2GP`) on 6 GB VRAM / constrained-RAM workstations. Designed to remain 100% generic and scale cleanly across any video project via JSON manifests (`configs/`), reusable prompt/overlay presets, blink-free anchor selection, and deterministic FFmpeg assembly.

## Subdirectories & System Boundaries
- **harness**: [harness/README.md](./harness/README.md) — Generic, config-driven Python package (`schema.py`, `ingest.py`, `smooth_gpu.py`, `graphics_cpu.py`, `compositor.py`, `qa.py`, `pipeline.py`) that overlaps GPU WanGP smoothing (Track A) with CPU feathered overlays/captions (Track B), enforces exact frame-count FFmpeg assembly, and runs automated QA (anchor blink, eye integrity, lip-sync, camera zoom drift, and overlay seam checks).
- **scripts**: [scripts/README.md](./scripts/README.md) — Local WanGP PowerShell launcher (`launch_wangp.ps1`) with configurable `$WanGpRoot` / `$env:WANGP_ROOT`, cache redirection, and low-RAM safety checks.
- **configs**: [configs/example_project.json](./configs/example_project.json) — Reusable starter template demonstrating `default_prompt_presets`, per-shot `prompt_presets`, and resolution-independent `OVERLAY_PRESETS`.
- **docs**:
  - [docs/CONSISTENCY_GUIDELINES.md](./docs/CONSISTENCY_GUIDELINES.md) — Production rules for character identity lock, prompt discipline, zero-diffusion text/overlays, Wan 2.2 frame math, low-RAM safety, and adversarial QA.
  - [docs/SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md](./docs/SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md) — Two-track overlapping pipeline architecture and design choices.
  - [docs/RESOURCE_ANALYSIS_AND_SETUP.md](./docs/RESOURCE_ANALYSIS_AND_SETUP.md) — Hardware snapshot, live RAM/pagefile/disk analysis, and WanGP low-RAM/low-VRAM tuning guide.

## Global Invariants
- All virtual environments, model weights, and runtime caches (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `GRADIO_TEMP_DIR`, `TMP`, `TEMP`, `UV_CACHE_DIR`) are pinned under `cfg.wangp.cache_root` (`WANGP_CACHE_ROOT` or `<WANGP_ROOT>\.cache`) to keep system drives clean.
- Default launch parameters cap pinned ("reserved") RAM at 30% (`--perc-reserved-mem-max 0.30`, validated to `[0.1, 0.7]`) and use block-swapping (`--profile 4`, or `--profile 5` when free RAM drops below 10–12 GB).
- Readable text, UI monitors, and motion graphics are never left solely to 480p diffusion; they are composited cleanly at full target resolution over the AI-smoothed character layer with exact `probe_frame_count` assertions and seam QA.
- Episode-specific project manifests and one-off scripts are excluded from version control (`.gitignore`), keeping the repository strictly generic.

## Global Side Effects
- Creates cache directories under `cfg.wangp.cache_root` (`F:\Wan2GP\.cache` by default) and writes rendered clips, masks, QA contact sheets/reports, and assembled MP4s under `outputs/` (gitignored).
- Invokes local `ffmpeg`, `ffprobe`, and WanGP (`wgp.py`) subprocesses during ingest, rendering, composition, and QA.

## System Verification
- Run: `powershell -ExecutionPolicy Bypass -File .\scripts\launch_wangp.ps1 -DryRun`
- Run: `F:\Wan2GP\env_uv\Scripts\ruff.exe check harness/ tests/`
- Run: `F:\Wan2GP\env_uv\Scripts\python.exe -m unittest discover -s tests -v`
