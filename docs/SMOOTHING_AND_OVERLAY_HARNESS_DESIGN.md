# 3D-to-Human-Like Video Smoothing & Overlapping Motion-Graphics Harness (Design Draft)

## 1. Problem & Goal

Raw 3D renders (e.g., Blender EEVEE character animations) solve **identity, framing, and text precision**, but look stiff and mechanical—especially in facial micro-expressions, eye blinks, head turns, and hand gestures.

Conversely, pure AI video diffusion (e.g., Wan 2.2 FastWan 5B on a 6 GB RTX 4050) produces **fluid, organic, human-like motion**, but **destroys small text, UI cards, logos, and motion graphics**.

### Core Design Principle: Separate Organic Motion from Crisp Graphics
> **Let local AI diffusion handle ONLY what it excels at (smooth, human-like character motion), and composite ALL text, monitor cards, motion graphics, captions, and visual effects cleanly on top in a decoupled, overlapping pipeline.**

---

## 2. High-Level Overlapping Pipeline Architecture

Instead of running sequentially (render 3D → wait → smooth all shots → wait → build cards/captions/SFX → composite), the harness runs **two overlapping tracks** synchronized by a single **Frame-Exact Timing Manifest (`shot_plan.json` / `timeline.json`)**:

```mermaid
flowchart LR
    IN["Input: Raw 3D Video<br/>(or Shot Keyframes + Timeline)"] --> SPLIT["1. Shot Splitter &<br/>Region Detector"]

    SPLIT --> TRACK_A["Track A (GPU — WanGP)<br/>3D -> Human-Like Motion Pass"]
    SPLIT --> TRACK_B["Track B (CPU — Parallel)<br/>Motion Graphics, Text & Audio Pass"]

    subgraph GPU["Track A: GPU Stream (RTX 4050 6 GB)"]
        TRACK_A --> A1["WanGP I2V / V2V Pass<br/>(ti2v_2_2_fastwan / Profile 4)"]
        A1 --> A2["Optional Motion Polish<br/>(RIFE 2x / Lip-Sync Multitalk)"]
        A2 --> A3["Shot QA Gate<br/>(Identity, Hair, Eyes, Frame Count)"]
    end

    subgraph CPU["Track B: CPU Stream (Overlapped)"]
        TRACK_B --> B1["Clean Text & UI Cards<br/>(RGBA / Crisp 1080p PNGs)"]
        B1 --> B2["Motion Graphics & Sweeps<br/>(Highlight Sweeps, Lower Thirds, Masks)"]
        B2 --> B3["Audio & Kinetic Captions<br/>(Voiceover, BGM, SFX, ASS/SRT)"]
    end

    A3 --> COMP["3. Deterministic FFmpeg Compositor<br/>(Feathered Masks + Alpha Overlays + Mux)"]
    B3 --> COMP
    COMP --> OUT["Final 1080p Smooth Video<br/>(Human-Like Motion + Razor-Sharp Graphics)"]
```

### Why Overlapping Works on This Laptop (RTX 4050 + i7-13700HX + 32 GB RAM)
- **Track A** is **GPU-bound** (WanGP `ti2v_2_2_fastwan` using `--profile 4 --perc-reserved-mem-max 0.30` and 6 GB VRAM).
- **Track B** is **CPU/IO-bound** (rendering clean monitor cards, generating feathered alpha masks, rendering transparent motion-graphic overlays, mixing audio, generating captions).
- Running Track B while Track A is diffusing on the GPU cuts end-to-end wall-clock time without competing for VRAM.

---

## 3. Proposed Harness Stages & Contracts

### Stage 1: Ingestion & Shot Normalization
- **Inputs**:
  - Either a **raw 3D `.mp4`** (auto-split via scene-change detection or explicit timecodes) OR a **shot manifest + keyframes** (`shot_plan.json` / `blender_shot_plan.json`).
  - Optional **Character Identity Bible** (canonical reference frames + short traits lock, e.g., jet-black bob hair, dark brown eyes, amber glasses).
- **Outputs**:
  - `timeline.json`: Canonical shot list with exact `start_frame`, `end_frame`, `n_frames`, `fps`, and `wan_video_length` (enforcing Wan 2.2's `4k + 1` rule and `wan_video_length >= n_frames`).
  - Per-shot clean anchor frames (`shot_XX_anchor.png`) and optional motion-reference clips.

### Stage 2 (Track A): Local WanGP Human-Like Smoothing Engine
- **Two Smoothing Modes (configurable per shot)**:
  1. **Keyframe-Anchored I2V (`image_prompt_type: "S"`)** — Best when the input is a static/semi-static 3D frame and you want Wan 2.2 to invent natural blinks, breathing, head tilt, and hand gestures (3 steps, ~25–45s per shot on RTX 4050).
  2. **Video-to-Video / Control-Guided Smoothing (V2V)** — Best when the user provides a full 3D animated video whose camera move and blocking must be preserved, while diffusion smooths skin, cloth, hair, micro-expressions, and lighting.
- **Hardware & Memory Guardrails**:
  - All caches and weights pinned to `F:\Wan2GP` (`HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `TMP`, `TEMP`).
  - Bounded pinned RAM (`--perc-reserved-mem-max 0.30` for Profile 4; automatic fallback to `--profile 5` if free RAM < 10 GB).
  - Offline-first (`--offline` once weights are cached) with IPv4 preference hook for Hugging Face.
- **Optional Polish Sub-Passes**:
  - **Lip-Sync Pass**: Swap to `i2v_2_2_multitalk` (or audio-driven lip-sync) on speaking close-ups where phoneme-locked mouth movement matters.
  - **Frame Interpolation**: Optional RIFE pass for ultra-smooth 48/60 fps motion if desired.

### Stage 3 (Track B — Overlapped): Motion Graphics, Text & Overlay Layer
- **Rule**: Never rely on diffusion for readable text, logos, charts, or UI widgets.
- **Overlay Layer Types**:
  1. **Pinned / Feathered Region Overlays** (e.g., upper newsroom monitor cards `x=[104..976], y=[114..634]` with 8 px alpha feathering so hair/heads at `y >= 648` are never clipped).
  2. **Transparent Motion Graphics (RGBA `.mov`/`.png` sequences)**: Animated highlight sweeps, callout arrows, stat pills, lower-thirds, and desk nameplates rendered cleanly in Python/Pillow, Manim, or HTML/Playwright and composited with alpha blending.
  3. **Kinetic Captions & Effects**: Burned `.ass` subtitles, screen shakes, zoom punches, and color grading applied *after* diffusion at full `1080×1920` (or `1920×1080`).

### Stage 4: Automated QA Gate & Targeted Re-Render Loop
Before final assembly (and after assembly), the harness runs lightweight checks so bad shots are fixed surgically instead of re-rendering the entire video:
- **Deterministic Checks**:
  - Exact frame count verification (`probe_frame_count(clip) == n_frames`) to prevent audio/caption drift.
  - Resolution, FPS, and color-space normalization (`1080×1920`, 24 fps, `yuv420p`).
- **Visual Spot-Check / Targeted Re-Roll**:
  - Re-render individual failed shots via `--shots shot_02,shot_05` with an incremented seed (e.g., fixing eye-color drift or desk sign typos in ~45s per shot instead of re-running all 8 shots).

### Stage 5: Deterministic FFmpeg Compositor
- Composes in strict z-order:
  1. Upscaled & frame-exact AI-smoothed base video (Track A)
  2. Feathered static/animated region replacements (e.g., System Card monitors, desk plaques)
  3. Transparent RGBA motion graphics & visual effects (Track B)
  4. Kinetic captions (`.ass`) + Master audio mix (`master_mix.wav`)
- Emits both `_clean.mp4` (no captions, ready for manual editing/effects in Premiere/DaVinci/CapCut) and `_final.mp4` (publish-ready).

---

## 4. Directory Structure

Inside `local-video-gen/`, the harness cleanly separates concerns:

```text
local-video-gen/
├── README.md                                  # EGM Root Blueprint (Hay)
├── configs/
│   └── example_project.json                   # Generic starter project manifest
├── docs/
│   ├── CONSISTENCY_GUIDELINES.md              # Character, framing, overlay & QA rules
│   ├── RESOURCE_ANALYSIS_AND_SETUP.md         # Hardware & low-RAM operating guide
│   └── SMOOTHING_AND_OVERLAY_HARNESS_DESIGN.md # This architecture doc
├── scripts/                                   # Local launcher (EGM Peanut)
│   ├── README.md
│   └── launch_wangp.ps1
├── harness/                                   # Generic multi-project harness (EGM Peanut)
│   ├── README.md
│   ├── schema.py                              # Project manifest schema, presets & validation
│   ├── ingest.py                              # Raw 3D video splitter & blink-free anchor selector
│   ├── smooth_gpu.py                          # Track A: WanGP I2V/T2V runner + prompt presets
│   ├── graphics_cpu.py                        # Track B: Overlapped feathered masks & captions
│   ├── compositor.py                          # Deterministic FFmpeg multi-layer compositor
│   ├── qa.py                                  # Automated eye/lip/zoom/seam/blink QA & sheets
│   └── pipeline.py                            # CLI orchestrator overlapping Track A & Track B
└── tests/
    └── test_harness.py                        # Unit & FFmpeg end-to-end integration tests
```

---

## 5. Open Design Decisions to Confirm Before Coding

1. **Primary Input Format**: Will you mostly feed a **single raw 3D `.mp4`** (auto-split by scene cuts / timecodes) or **per-shot Blender exports + `shot_plan.json`**?
2. **Smoothing Fidelity vs. Creativity**: For raw 3D videos, do you want **V2V (preserve exact 3D pose/timing, smooth motion/skin/expressions)** or **I2V from keyframes (let Wan 2.2 generate freer, more human-like gestures)**—or per-shot switching?
3. **Lip-Sync Priority**: Is prompt-driven mouth motion enough for now, or should Track A include an optional **audio-driven lip-sync (`i2v_2_2_multitalk`)** mode for close-up talking shots?
4. **Handoff Format for Manual Text/Effects**: Besides `_clean.mp4` (no text/captions) and `_final.mp4`, do you also want **separate transparent RGBA overlay tracks** exported for manual tweaking in a video editor?
