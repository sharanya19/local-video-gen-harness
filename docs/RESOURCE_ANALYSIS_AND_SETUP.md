# Local Video Generation (WanGP) — Resource Analysis & Setup Guide

**Machine Snapshot (2026-12-13)**

## 1. Hardware & Live Resource Analysis

| Resource | Total / Spec | Current Free (Typical Load) | Assessment |
| :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop (Ada Lovelace, Driver 591.74 / CUDA 13.1) | **6.0 GB VRAM** (`6141 MiB`, 0 MiB idle) | Supports FP8/BF16, Triton 3.7, WGPKernels, SageGP, and Extreme Chunker. |
| **CPU** | Intel Core i7-13700HX | — | Fast CPU for text encoders and block swapping. |
| **Physical RAM** | **31.73 GB** | **15.74 GB free** (15.99 GB used) | **Primary bottleneck under multitasking.** Chrome (~3.5+ GB), Memory Compression (1.64 GB), Antigravity/IDE (~1+ GB), and Defender (~0.5 GB) consume ~16 GB at baseline. |
| **Virtual / Pagefile** | **45.73 GB** commit (`D:\pagefile.sys` = 14.3 GB) | **25.45 GB** commit free | Adequate overflow buffer, but `D:` only has 17.7 GB free so avoid heavy paging. |
| **Disk `C:`** | ~415.5 GB | **15.8 GB free** | **Do not store models or caches here.** |
| **Disk `D:`** | ~146.4 GB | **17.7 GB free** | Holds `D:\pagefile.sys` — keep free. |
| **Disk `F:`** | ~390.7 GB | **101.0 GB free** | **Install target (`F:\Wan2GP`)** for venv, models, and all caches. |

---

## 2. Addressing the RAM Concern (When 32 GB Is Not Free)

Because your baseline desktop usage already consumes ~15–16 GB of RAM, you effectively have **12–16 GB of usable RAM** when multitasking (or ~20–22 GB if you close Chrome).

WanGP v21.21 handles this directly with four mechanisms:

1. **Cap Pinned ("Reserved") RAM (`--perc-reserved-mem-max 0.30`)**
   - By default on Windows, WanGP pins up to **40%** of total RAM (~12.7 GB) as non-pageable memory, which can starve Chrome/IDE when only 15 GB is free.
   - Our launcher caps this to **30% (~9.5 GB)** by default (and you can lower it to `0.20`–`0.25` when multitasking heavily).
2. **Choose the Right Memory Profile**
   - **`-Profile 4`** *(Default)*: Keeps only the active main model in Reserved RAM and streams transformer blocks to the 6 GB RTX 4050. Best balance when **14+ GB RAM** is free.
   - **`-Profile 4.5`** *(Profile 4+)*: Sends one block at a time to save ~1 GB extra VRAM if a high-res or long clip hits VRAM limits.
   - **`-Profile 5`** *(Fail-safe Low RAM + Low VRAM)*: Uses **almost zero Reserved RAM** and streams everything part-by-part. Use this whenever free RAM drops below **10–12 GB** or when running large 14B models alongside Chrome/IDE.
   - **`-Profile 0`**: Releases Reserved RAM between models (no permanent pinning) + Dynamic VRAM Preload. Good when switching between video, image, and audio models.
3. **Direct Checkpoint Reads (Smart Streaming from Disk)**
   - In WanGP UI: **Configuration → RAM/VRAM Management → Direct Checkpoint Reads** → keep on **Auto - Cache First** (or switch to **Auto - Direct First** if RAM is under 12 GB free).
   - Streams weights directly from `F:\Wan2GP` without duplicating them in Windows file cache, preventing OOM crashes even if free RAM is tight.
4. **Low-VRAM Safeguards (6 GB RTX 4050)**
   - **Configuration → Performance → Smart Inputs Chunker**: set to **Auto** (falls back to **Extreme Chunker** automatically when VRAM is tight).
   - **Configuration → VRAM Management → VAE Tiling**: set to **Auto**.

---

## 3. Recommended Models for Your Free-RAM Budget

| Model | Quantization | Typical RAM Needed | Fits with Chrome Open (~14 GB Free)? | Recommended Profile |
| :--- | :--- | :--- | :--- | :--- |
| **Wan 2.1 / 2.2 (1.3B)** | INT8 / FP8 | ~4–6 GB | **Yes (comfortable)** | `-Profile 4` |
| **LTX-Video / LTX-2** | INT8 / FP8 | ~5–8 GB | **Yes (comfortable)** | `-Profile 4` |
| **Wan 2.1 / 2.2 (14B)** | INT8 / GGUF Q4 | ~14–18 GB | **Tight** — use `-Profile 5` or close Chrome | `-Profile 5` (or `-Profile 4` with Chrome closed) |
| **HunyuanVideo** | INT8 / Q4 | ~14–18 GB | **Tight** — use `-Profile 5` or close Chrome | `-Profile 5` |

---

## 4. Installation Layout (`F:\Wan2GP`)

- **Repository**: `F:\Wan2GP`
- **Python Environment**: `F:\Wan2GP\env_uv` (Python 3.11.14 via `uv`)
- **PyTorch Stack**: `torch==2.10.0`, `torchvision==0.25.0`, `torchaudio==2.10.0` (CUDA 13.0)
- **RTX 4050 Acceleration Kernels**: `WGPKernels 1.8.0+cu130`, `triton-windows 3.7.x`, `SageGP 1.0.6+cu130`
- **Caches (all redirected off `C:`)**: `F:\Wan2GP\.cache\{huggingface,torch,triton,gradio,tmp,uv}`

---

## 5. Launching WanGP

From PowerShell:

```powershell
# Normal multitasking launch (Profile 4, max 30% pinned RAM)
.\local-video-gen\scripts\launch_wangp.ps1

# Heavy multitasking / low free RAM (<12 GB free) or 14B models
.\local-video-gen\scripts\launch_wangp.ps1 -Profile 5 -MaxReservedRamFraction 0.20

# Dry-run check (verifies environment, paths, and free RAM without starting UI)
.\local-video-gen\scripts\launch_wangp.ps1 -DryRun
```
