# WanGP Local Launcher (`scripts/`)

## Overview
Provides PowerShell automation for launching local WanGP video generation with all runtime caches redirected off `C:`/`D:` and bounded pinned RAM defaults for 6 GB VRAM / multitasking workstations.

## Interface
- `[launch_wangp.ps1:-WanGpRoot]` — `[string]` parameter specifying the WanGP installation directory (defaults to `$env:WANGP_ROOT`, falling back to `F:\Wan2GP`).
- `[launch_wangp.ps1:-Profile]` — `[string]` parameter (`ValidateSet`: `"0"`, `"1"`, `"2"`, `"3"`, `"3.5"`, `"4"`, `"4.5"`, `"5"`; default `"4"`).
- `[launch_wangp.ps1:-MaxReservedRamFraction]` — `[double]` parameter (`ValidateRange`: `0.1..0.7`; default `0.30`).
- `[launch_wangp.ps1:-Attention]` — `[string]` parameter (`ValidateSet`: `"auto"`, `"sdpa"`, `"flash"`, `"sage"`, `"sage2"`; default `"auto"`).
- `[launch_wangp.ps1:-ServerPort]` — `[int]` parameter (default `7860`).
- `[launch_wangp.ps1:-Listen]` / `[launch_wangp.ps1:-DryRun]` — `[switch]` parameters.
- `[launch_wangp.ps1:Get-AvailableRamGB]` — Returns free physical RAM in GB rounded to 2 decimal places via `Win32_OperatingSystem`.
- `[launch_wangp.ps1:Initialize-CacheDirectories]` — Ensures cache subdirectories exist under `[string]$Root`.

## Invariants
- `[launch_wangp.ps1:Set-StrictMode]` — Enforces `StrictMode Latest` and `$ErrorActionPreference = "Stop"`; resolves `$VenvPython` from `$env:WANGP_PYTHON` or `$WanGpRoot\env_uv\Scripts\python.exe` and throws if `$VenvPython` or `$WanGpRoot\wgp.py` is missing.
- `[launch_wangp.ps1:$MaxReservedRamFraction]` — Bounded to `[0.1, 0.7]` and serialized with `CultureInfo::InvariantCulture`; `--attention` is omitted when `$Attention` is `"auto"`.
- `[launch_wangp.ps1:$CacheRoot]` — Uses `$env:WANGP_CACHE_ROOT` if set, otherwise `$WanGpRoot\.cache`.

## Side Effects
- `[launch_wangp.ps1:Initialize-CacheDirectories]` — Creates missing `huggingface`, `huggingface\hub`, `torch`, `triton`, `gradio`, `tmp`, and `uv` directories under `$CacheRoot` and mutates process cache environment variables (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `GRADIO_TEMP_DIR`, `TMP`, `TEMP`, `UV_CACHE_DIR`).
- `[launch_wangp.ps1:Write-Warning]` — Logs free RAM, low-RAM warnings (`< 10.0 GB`) or tips (`< 14.0 GB` with Profile `"4"`), and launch command; when `-DryRun` is not set, runs `python.exe wgp.py` inside `$WanGpRoot` via `Push-Location`/`Pop-Location`.

## Verification
- Run: `powershell -ExecutionPolicy Bypass -File .\scripts\launch_wangp.ps1 -DryRun`
