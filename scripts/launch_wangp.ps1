<#
.SYNOPSIS
    Launches WanGP from F:\Wan2GP with all caches redirected to F: and low-RAM/low-VRAM safety defaults.
.DESCRIPTION
    Checks currently available physical RAM, warns if free RAM is tight, redirects Hugging Face / PyTorch /
    Triton / Gradio / Temp caches to F:\Wan2GP\.cache so C: and D: stay clean, and starts F:\Wan2GP\wgp.py.
#>
[CmdletBinding()]
param(
    [string]$WanGpRoot = $(if ($env:WANGP_ROOT) { $env:WANGP_ROOT } else { "F:\Wan2GP" }),

    [ValidateSet("0", "1", "2", "3", "3.5", "4", "4.5", "5")]
    [string]$Profile = "4",

    [ValidateRange(0.1, 0.7)]
    [double]$MaxReservedRamFraction = 0.30,

    [ValidateSet("auto", "sdpa", "flash", "sage", "sage2")]
    [string]$Attention = "auto",

    [int]$ServerPort = 7860,

    [switch]$Listen,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$VenvPython = if ($env:WANGP_PYTHON) { $env:WANGP_PYTHON } else { Join-Path $WanGpRoot "env_uv\Scripts\python.exe" }
$EntryScript = Join-Path $WanGpRoot "wgp.py"
$CacheRoot = if ($env:WANGP_CACHE_ROOT) { $env:WANGP_CACHE_ROOT } else { Join-Path $WanGpRoot ".cache" }

function Get-AvailableRamGB {
    $os = Get-CimInstance Win32_OperatingSystem
    return [math]::Round($os.FreePhysicalMemory / 1MB, 2)
}

function Initialize-CacheDirectories {
    param([string]$Root)
    $dirs = @(
        (Join-Path $Root "huggingface"),
        (Join-Path $Root "huggingface\hub"),
        (Join-Path $Root "torch"),
        (Join-Path $Root "triton"),
        (Join-Path $Root "gradio"),
        (Join-Path $Root "tmp"),
        (Join-Path $Root "uv")
    )
    foreach ($dir in $dirs) {
        if (-not (Test-Path $dir)) {
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
        }
    }
}

if (-not (Test-Path $VenvPython)) {
    throw "WanGP Python environment not found at $VenvPython"
}
if (-not (Test-Path $EntryScript)) {
    throw "WanGP entrypoint not found at $EntryScript"
}

$freeRamGB = Get-AvailableRamGB
Write-Host "Current free physical RAM: $freeRamGB GB" -ForegroundColor Cyan

if ($freeRamGB -lt 10.0) {
    Write-Warning "Free RAM is under 10 GB ($freeRamGB GB). Consider closing browser tabs or launching with -Profile 5."
} elseif ($freeRamGB -lt 14.0 -and $Profile -eq "4") {
    Write-Host "Tip: Free RAM is $freeRamGB GB. If you run 14B models, consider -Profile 5 or -MaxReservedRamFraction 0.25." -ForegroundColor Yellow
}

Initialize-CacheDirectories -Root $CacheRoot

$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $CacheRoot "huggingface\hub"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:TRITON_CACHE_DIR = Join-Path $CacheRoot "triton"
$env:GRADIO_TEMP_DIR = Join-Path $CacheRoot "gradio"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"

$argsList = @(
    $EntryScript,
    "--profile", $Profile,
    "--perc-reserved-mem-max", $MaxReservedRamFraction.ToString([System.Globalization.CultureInfo]::InvariantCulture),
    "--server-port", $ServerPort.ToString()
)

if ($Attention -ne "auto") {
    $argsList += @("--attention", $Attention)
}
if ($Listen) {
    $argsList += "--listen"
}

Write-Host "Launching WanGP: $VenvPython $($argsList -join ' ')" -ForegroundColor Green

if ($DryRun) {
    Write-Host "[DryRun] Skipping process execution." -ForegroundColor Yellow
    return
}

Push-Location $WanGpRoot
try {
    & $VenvPython @argsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
