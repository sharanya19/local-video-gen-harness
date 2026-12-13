"""Adversarial QA utilities: probe video integrity, face/eye/lip crops, and audio-activity review."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from harness.compositor import probe_frame_count
from harness.schema import ProjectConfig, ShotConfig, load_project

AUDIO_DRIVEN_MODEL_MARKERS = (
    "multitalk",
    "infinitetalk",
    "avatar",
    "fantasy",
    "musetalk",
    "latentsync",
    "wav2lip",
)

_ASS_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2,3})$")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")

ADVERSARIAL_CHECKLIST: list[dict[str, str]] = [
    {
        "id": "eye_integrity",
        "check": (
            "Inspect eye_sheets (qa_sheet_eyes_XX.png) at 1:1 zoom against ANCHOR tiles for eye distortion, "
            "asymmetric pupils/irises, eye-color drift, double-eyelid artifacts, or glasses morphing."
        ),
    },
    {
        "id": "lip_sync",
        "check": (
            "Compare mouth shapes on eye_sheets (SPEAK/SILENT badges) and lip_sync metrics against "
            "audio_speech_activity windows: verify speaking host mouth articulates during active speech "
            "and silent co-hosts keep mouths closed; note lip_sync_mode (prompt_only_unaligned vs audio_driven)."
        ),
    },
    {
        "id": "identity_and_hair",
        "check": "Verify hair style/color, wardrobe, and facial identity stay locked across all frames.",
    },
    {
        "id": "anchor_blink_check",
        "check": (
            "Verify anchor_quality reports zero mid-blink/closed-eye anchor frames before I2V rendering "
            "(mid-blink anchors cause closed-eye starts and iris tint artifacts)."
        ),
    },
    {
        "id": "camera_and_framing",
        "check": (
            "Verify camera_drift reports no runaway zoom-in, head ghosting, or clipped hands/desk edges; "
            "apply prompt_presets=['locked_framing'] on any flagged shot."
        ),
    },
    {
        "id": "text_and_overlay_seams",
        "check": (
            "Verify overlay_seams passes and 1080p monitors/plaques are crisp with zero double-edge or feather seams."
        ),
    },
]


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Return video & audio stream metadata via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
            "-of",
            "json",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {res.stderr.strip()}")
    return json.loads(res.stdout)


def extract_shot_keyframes(
    cfg: ProjectConfig,
    video_path: Path,
    out_dir: Path,
    samples_per_shot: int = 6,
) -> list[tuple[str, list[Path]]]:
    """Extract evenly spaced frames (start/mid/end) for every shot in cfg from video_path."""
    if samples_per_shot < 1:
        raise ValueError("samples_per_shot must be >= 1")
    if cfg.fps <= 0:
        raise ValueError(f"cfg.fps must be positive (got {cfg.fps})")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video_metadata(video_path)
    duration = float(meta.get("format", {}).get("duration", 0.0) or 0.0)
    max_ts = max(0.0, duration - (3.0 / cfg.fps)) if duration > 0 else None

    results: list[tuple[str, list[Path]]] = []
    cursor = 0

    for shot in cfg.shots:
        n = shot.n_frames
        if samples_per_shot <= 1:
            offsets = [n // 2]
        else:
            lo = min(2, max(0, n - 1))
            hi = max(lo, n - 4)
            offsets = [
                round(lo + (hi - lo) * i / (samples_per_shot - 1))
                for i in range(samples_per_shot)
            ]

        shot_paths: list[Path] = []
        for idx, off in enumerate(offsets):
            abs_frame = cursor + off
            ts = abs_frame / cfg.fps
            if max_ts is not None:
                ts = min(ts, max_ts)
            out_png = out_dir / f"{shot.shot_id}_s{idx}_f{abs_frame:04d}.png"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.4f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(out_png),
            ]
            res = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if res.returncode != 0 or not out_png.exists():
                raise RuntimeError(f"Failed to extract frame {abs_frame} for {shot.shot_id}: {res.stderr}")
            shot_paths.append(out_png)

        results.append((shot.shot_id, shot_paths))
        cursor += n

    return results


def build_contact_sheets(
    shot_frames: list[tuple[str, list[Path]]],
    out_dir: Path,
    shots_per_sheet: int = 3,
    thumb_width: int = 360,
    prefix: str = "qa_sheet",
) -> list[Path]:
    """Assemble labeled multi-shot contact sheets (rows = shots, cols = sampled frames)."""
    if shots_per_sheet <= 0:
        raise ValueError("shots_per_sheet must be >= 1")
    valid_shots = [(sid, paths) for sid, paths in shot_frames if paths]
    if not valid_shots:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[Path] = []

    for sheet_idx in range(0, len(valid_shots), shots_per_sheet):
        chunk = valid_shots[sheet_idx : sheet_idx + shots_per_sheet]
        cols = max(len(paths) for _, paths in chunk)
        rows = len(chunk)

        with Image.open(chunk[0][1][0]) as sample_img:
            aspect = sample_img.height / sample_img.width
        thumb_h = round(thumb_width * aspect)
        pad = 12
        header_h = 28

        canvas_w = cols * thumb_width + (cols + 1) * pad
        canvas_h = rows * (thumb_h + header_h) + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for r, (shot_id, paths) in enumerate(chunk):
            y0 = pad + r * (thumb_h + header_h + pad)
            draw.text((pad, y0 + 4), shot_id, fill=(255, 240, 120))
            for c, p in enumerate(paths):
                x0 = pad + c * (thumb_width + pad)
                with Image.open(p) as raw_im:
                    im = raw_im.convert("RGB").resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + header_h))
                draw.text((x0 + 6, y0 + header_h + 6), p.stem.split("_")[-1], fill=(255, 255, 255))

        out_sheet = out_dir / f"{prefix}_{sheet_idx // shots_per_sheet + 1:02d}.png"
        canvas.save(out_sheet)
        sheet_paths.append(out_sheet)

    return sheet_paths


def build_face_crop_sheets(
    shot_frames: list[tuple[str, list[Path]]],
    out_dir: Path,
    shots_per_sheet: int = 3,
    thumb_width: int = 360,
    crop_box: tuple[float, float, float, float] = (0.15, 0.30, 0.85, 0.68),
    prefix: str = "qa_face_sheet",
) -> list[Path]:
    """Assemble magnified face/eye/mouth crop contact sheets for eye-distortion and lip-sync review."""
    if shots_per_sheet <= 0:
        raise ValueError("shots_per_sheet must be >= 1")
    rx0, ry0, rx1, ry1 = crop_box
    if not (0.0 <= rx0 < rx1 <= 1.0 and 0.0 <= ry0 < ry1 <= 1.0):
        raise ValueError(f"crop_box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 (got {crop_box})")
    valid_shots = [(sid, paths) for sid, paths in shot_frames if paths]
    if not valid_shots:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[Path] = []

    for sheet_idx in range(0, len(valid_shots), shots_per_sheet):
        chunk = valid_shots[sheet_idx : sheet_idx + shots_per_sheet]
        cols = max(len(paths) for _, paths in chunk)
        rows = len(chunk)

        with Image.open(chunk[0][1][0]) as sample_img:
            cw = max(1, round((rx1 - rx0) * sample_img.width))
            ch = max(1, round((ry1 - ry0) * sample_img.height))
            aspect = ch / cw
        thumb_h = round(thumb_width * aspect)
        pad = 12
        header_h = 28

        canvas_w = cols * thumb_width + (cols + 1) * pad
        canvas_h = rows * (thumb_h + header_h) + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for r, (shot_id, paths) in enumerate(chunk):
            y0 = pad + r * (thumb_h + header_h + pad)
            draw.text((pad, y0 + 4), f"{shot_id} [EYES & LIPS CROP]", fill=(120, 240, 255))
            for c, p in enumerate(paths):
                x0 = pad + c * (thumb_width + pad)
                with Image.open(p) as raw_im:
                    rgb = raw_im.convert("RGB")
                    box = (
                        round(rx0 * rgb.width),
                        round(ry0 * rgb.height),
                        round(rx1 * rgb.width),
                        round(ry1 * rgb.height),
                    )
                    crop = rgb.crop(box).resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
                canvas.paste(crop, (x0, y0 + header_h))
                draw.text((x0 + 6, y0 + header_h + 6), p.stem.split("_")[-1], fill=(255, 255, 255))

        out_sheet = out_dir / f"{prefix}_{sheet_idx // shots_per_sheet + 1:02d}.png"
        canvas.save(out_sheet)
        sheet_paths.append(out_sheet)

    return sheet_paths


def analyze_shot_audio_activity(
    cfg: ProjectConfig,
    wav_path: Path,
    rms_threshold: float = 0.02,
) -> list[dict[str, Any]]:
    """Compute per-shot speech energy telemetry from a 16-bit PCM WAV for lip-sync QA review."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV for audio analysis, got {sampwidth * 8}-bit")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    report: list[dict[str, Any]] = []
    cursor_frames = 0
    win_samples = max(1, int(sample_rate / cfg.fps))
    for shot in cfg.shots:
        start_s = int((cursor_frames / cfg.fps) * sample_rate)
        end_s = int(((cursor_frames + shot.n_frames) / cfg.fps) * sample_rate)
        seg = samples[start_s:end_s]
        if seg.size == 0:
            mean_rms = 0.0
            active_ratio = 0.0
        else:
            mean_rms = float(np.sqrt(np.mean(seg**2)))
            if seg.size < win_samples:
                active_ratio = 1.0 if mean_rms >= rms_threshold else 0.0
            else:
                n_wins = seg.size // win_samples
                trimmed = seg[: n_wins * win_samples].reshape(n_wins, win_samples)
                win_rms = np.sqrt(np.mean(trimmed**2, axis=1))
                active_ratio = float(np.mean(win_rms >= rms_threshold))
        report.append(
            {
                "shot_id": shot.shot_id,
                "mode": shot.mode,
                "start_sec": round(cursor_frames / cfg.fps, 3),
                "end_sec": round((cursor_frames + shot.n_frames) / cfg.fps, 3),
                "mean_rms": round(mean_rms, 4),
                "active_speech_ratio": round(active_ratio, 3),
                "requires_lip_sync_check": shot.mode != "canonical" and active_ratio >= 0.15,
            }
        )
        cursor_frames += shot.n_frames
    return report


def _parse_ass_time(raw: str) -> float | None:
    m = _ASS_TIME_RE.match(raw.strip())
    if not m:
        return None
    h, mn, s, frac = m.groups()
    denom = 100.0 if len(frac) == 2 else 1000.0
    return int(h) * 3600 + int(mn) * 60 + int(s) + int(frac) / denom


def parse_ass_dialogue_intervals(ass_path: Path | None) -> list[tuple[float, float, str]]:
    """Parse ASS subtitle Dialogue lines into (start_sec, end_sec, plain_text) tuples."""
    if ass_path is None or not ass_path.exists():
        return []
    intervals: list[tuple[float, float, str]] = []
    for line in ass_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        start = _parse_ass_time(parts[1])
        end = _parse_ass_time(parts[2])
        if start is None or end is None or end <= start:
            continue
        text = _ASS_TAG_RE.sub("", parts[9]).replace(r"\N", " ").strip()
        intervals.append((start, end, text))
    return intervals


def _load_mono_pcm_16k(audio_source: Path) -> tuple[np.ndarray, int] | None:
    """Decode an audio or video file to 16 kHz mono float32 samples in [-1, 1]."""
    with tempfile.TemporaryDirectory() as tmp:
        wav_tmp = Path(tmp) / "mono16k.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            str(wav_tmp),
        ]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0 or not wav_tmp.exists() or wav_tmp.stat().st_size <= 44:
            return None
        with wave.open(str(wav_tmp), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, sr


def extract_audio_rms_per_frame(
    cfg: ProjectConfig,
    video_path: Path,
    total_frames: int,
) -> np.ndarray | None:
    """Return per-frame audio RMS energy (linear [0, 1]) aligned to cfg.fps, or None if unavailable."""
    if total_frames <= 0:
        return None
    source: Path | None = None
    if cfg.audio.master_wav:
        candidate = cfg.resolve_path(cfg.audio.master_wav)
        if candidate.exists():
            source = candidate
    if source is None:
        source = video_path
    decoded = _load_mono_pcm_16k(source)
    if decoded is None:
        return None
    samples, sr = decoded
    if len(samples) == 0:
        return None

    rms = np.zeros(total_frames, dtype=np.float32)
    spf = sr / float(cfg.fps)
    for f in range(total_frames):
        i0 = round(f * spf)
        i1 = round((f + 1) * spf)
        seg = samples[i0 : min(len(samples), max(i0 + 1, i1))]
        if len(seg) > 0:
            rms[f] = float(np.sqrt(np.mean(seg * seg)))
    return rms


def _is_speech_at_time(
    ts: float,
    fps: int,
    audio_rms: np.ndarray | None,
    ass_intervals: list[tuple[float, float, str]],
    rms_threshold: float = 0.02,
) -> bool:
    """Determine whether speech is active at timestamp ts using captions and/or audio RMS."""
    if ass_intervals:
        for s, e, _ in ass_intervals:
            if s <= ts <= e:
                return True
    if audio_rms is not None and len(audio_rms) > 0:
        idx = min(len(audio_rms) - 1, max(0, round(ts * fps)))
        lo = max(0, idx - 1)
        hi = min(len(audio_rms), idx + 2)
        if float(np.max(audio_rms[lo:hi])) >= rms_threshold:
            return True
    return False


def _find_uppermost_skin_box(
    img_rgb: np.ndarray,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int] | None:
    """Locate the uppermost significant face-like skin cluster in the normalized search band."""
    h, w, _ = img_rgb.shape
    x0s, x1s = int(w * x_range[0]), int(w * x_range[1])
    y0s, y1s = int(h * y_range[0]), int(h * y_range[1])
    if x1s <= x0s + 4 or y1s <= y0s + 4:
        return None

    roi = img_rgb[y0s:y1s, x0s:x1s].astype(np.float32)
    r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    mask = (y > 55) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)

    if exclude_boxes:
        for ex0, ey0, ex1, ey1 in exclude_boxes:
            ix0 = max(0, ex0 - x0s)
            iy0 = max(0, ey0 - y0s)
            ix1 = min(x1s - x0s, ex1 - x0s)
            iy1 = min(y1s - y0s, ey1 - y0s)
            if ix1 > ix0 and iy1 > iy0:
                mask[iy0:iy1, ix0:ix1] = False

    min_pixels = max(40, int(0.0012 * (x1s - x0s) * (y1s - y0s)))
    if int(mask.sum()) < min_pixels:
        return None

    row_counts = mask.sum(axis=1)
    max_row = int(row_counts.max())
    if max_row < 4:
        return None

    thresh = max(3, int(0.25 * max_row))
    active_rows = np.where(row_counts >= thresh)[0]
    if len(active_rows) == 0:
        return None

    run_start = int(active_rows[0])
    run_end = run_start
    max_head_h = max(24, int(0.22 * h))
    for r_idx in active_rows[1:]:
        ri = int(r_idx)
        if ri - run_end > max(6, int(0.02 * h)) or (ri - run_start) > max_head_h:
            break
        run_end = ri

    head_mask = np.zeros_like(mask)
    head_mask[run_start : run_end + 1, :] = mask[run_start : run_end + 1, :]
    hys, hxs = np.where(head_mask)
    if len(hxs) < max(20, min_pixels // 2):
        hys, hxs = np.where(mask)

    fx0 = int(np.percentile(hxs, 4)) + x0s
    fx1 = int(np.percentile(hxs, 96)) + x0s
    fy0 = int(np.percentile(hys, 2)) + y0s
    fy1 = int(np.percentile(hys, 98)) + y0s
    fw = max(8, fx1 - fx0)
    # Cap face height relative to face width so neck/chest/hands never pull the crop downward.
    max_face_h = max(12, int(fw * 1.28))
    if (fy1 - fy0) > max_face_h:
        fy1 = fy0 + max_face_h
    fh = max(8, fy1 - fy0)
    side = max(fw, fh)
    cx, cy = (fx0 + fx1) // 2, (fy0 + fy1) // 2
    half = max(16, int(side * 0.65))
    bx0, by0 = max(0, cx - half), max(0, cy - half)
    bx1, by1 = min(w, cx + half), min(h, cy + half)
    if bx1 <= bx0 + 8 or by1 <= by0 + 8:
        return None
    return (bx0, by0, bx1, by1)


def detect_face_boxes(
    img_rgb: np.ndarray,
    n_characters: int = 1,
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Detect 1 or 2 face bounding boxes (x0, y0, x1, y1) with clean portrait fallbacks."""
    h, w, _ = img_rgb.shape
    if n_characters >= 2:
        left = _find_uppermost_skin_box(img_rgb, (0.02, 0.50), (0.20, 0.70), exclude_boxes=exclude_boxes)
        right = _find_uppermost_skin_box(img_rgb, (0.50, 0.98), (0.20, 0.70), exclude_boxes=exclude_boxes)
        if left is None:
            left = (int(0.05 * w), int(0.32 * h), int(0.45 * w), int(0.62 * h))
        if right is None:
            right = (int(0.55 * w), int(0.32 * h), int(0.95 * w), int(0.62 * h))
        return [left, right]

    solo = _find_uppermost_skin_box(img_rgb, (0.12, 0.88), (0.18, 0.70), exclude_boxes=exclude_boxes)
    if solo is None:
        solo = (int(0.25 * w), int(0.22 * h), int(0.75 * w), int(0.58 * h))
    return [solo]


def _resolve_shot_face_boxes(
    cfg: ProjectConfig,
    shot: ShotConfig,
    frame_paths: list[Path],
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Compute locked (character_label, bbox) pairs for a shot using its anchor or median frame."""
    labels = shot.characters if shot.characters else ["subject"]
    n_chars = min(2, max(1, len(labels)))
    ref_img: np.ndarray | None = None
    sample_shape: tuple[int, int] | None = None
    if frame_paths:
        with Image.open(frame_paths[len(frame_paths) // 2]) as im:
            arr = np.array(im.convert("RGB"))
            sample_shape = (arr.shape[1], arr.shape[0])
            ref_img = arr

    if shot.anchor_image:
        anchor_path = cfg.resolve_path(shot.anchor_image)
        if anchor_path.exists():
            with Image.open(anchor_path) as aim:
                a_rgb = aim.convert("RGB")
                if sample_shape is not None and a_rgb.size != sample_shape:
                    a_rgb = a_rgb.resize(sample_shape, Image.Resampling.LANCZOS)
                ref_img = np.array(a_rgb)

    if ref_img is None:
        return []

    exclude_boxes = [(ov.x0, ov.y0, ov.x1, ov.y1) for ov in shot.overlays]
    boxes = detect_face_boxes(ref_img, n_characters=n_chars, exclude_boxes=exclude_boxes)
    return [(labels[i] if i < len(labels) else f"char_{i + 1}", b) for i, b in enumerate(boxes)]


def _crop_eye_band(face_rgb: np.ndarray) -> np.ndarray:
    fh, fw, _ = face_rgb.shape
    if fh < 4 or fw < 4:
        return face_rgb
    y0 = min(fh - 2, int(fh * 0.28))
    y1 = min(fh, max(y0 + 2, int(fh * 0.56)))
    x0 = min(fw - 2, int(fw * 0.18))
    x1 = min(fw, max(x0 + 2, int(fw * 0.82)))
    return face_rgb[y0:y1, x0:x1]


def _crop_mouth_band(face_rgb: np.ndarray) -> np.ndarray:
    fh, fw, _ = face_rgb.shape
    if fh < 4 or fw < 4:
        return face_rgb
    y0 = min(fh - 2, int(fh * 0.58))
    y1 = min(fh, max(y0 + 2, int(fh * 0.84)))
    x0 = min(fw - 2, int(fw * 0.28))
    x1 = min(fw, max(x0 + 2, int(fw * 0.72)))
    return face_rgb[y0:y1, x0:x1]


def _eye_symmetry_score(eye_band: np.ndarray) -> float:
    gray = (
        0.299 * eye_band[..., 0].astype(np.float32)
        + 0.587 * eye_band[..., 1].astype(np.float32)
        + 0.114 * eye_band[..., 2].astype(np.float32)
    )
    half = gray.shape[1] // 2
    if half < 4:
        return 1.0
    left = gray[:, :half]
    right_flipped = gray[:, gray.shape[1] - half :][:, ::-1]
    l_zero = left - left.mean()
    r_zero = right_flipped - right_flipped.mean()
    denom = float(np.linalg.norm(l_zero) * np.linalg.norm(r_zero))
    if denom < 1e-5:
        return 1.0
    return float(np.clip(np.sum(l_zero * r_zero) / denom, -1.0, 1.0))


def _eye_dark_chroma_mean(eye_band: np.ndarray) -> np.ndarray:
    """Mean luminance-centered RGB chroma of dark iris/pupil pixels (invariant to global brightness)."""
    rgb = eye_band.reshape(-1, 3).astype(np.float32)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    cutoff = float(np.percentile(luma, 15))
    dark = rgb[luma <= cutoff]
    if len(dark) == 0:
        dark = rgb
    mean_rgb = dark.mean(axis=0)
    return mean_rgb - float(mean_rgb.mean())


def _eye_cool_chroma_score(eye_band: np.ndarray) -> float:
    """Mean top-5% cool-chroma excess (max(B, G) - R) on non-background pixels (luma < 175)."""
    rgb = eye_band.reshape(-1, 3).astype(np.float32)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    iris_candidates = rgb[(luma >= 20.0) & (luma <= 175.0)]
    if len(iris_candidates) == 0:
        return 0.0
    cool = np.maximum(iris_candidates[:, 1], iris_candidates[:, 2]) - iris_candidates[:, 0]
    cutoff = float(np.percentile(cool, 95))
    top = cool[cool >= cutoff]
    return float(top.mean()) if len(top) > 0 else 0.0


def _eye_edge_energy(eye_band: np.ndarray) -> float:
    gray = (
        0.299 * eye_band[..., 0].astype(np.float32)
        + 0.587 * eye_band[..., 1].astype(np.float32)
        + 0.114 * eye_band[..., 2].astype(np.float32)
    )
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    return float(0.5 * (np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()))


def analyze_eye_integrity(
    cfg: ProjectConfig,
    shot_frames: list[tuple[str, list[Path]]],
    face_boxes_map: dict[str, list[tuple[str, tuple[int, int, int, int]]]],
) -> dict[str, Any]:
    """Compute automated eye-integrity metrics (symmetry, color drift, sharpness) per non-canonical shot."""
    shot_by_id = {s.shot_id: s for s in cfg.shots}
    per_shot: dict[str, Any] = {}
    flagged_shots: list[str] = []

    for shot_id, paths in shot_frames:
        shot = shot_by_id.get(shot_id)
        if shot is None or shot.mode == "canonical" or not paths:
            continue
        char_boxes = face_boxes_map.get(shot_id, [])
        if not char_boxes:
            continue

        with Image.open(paths[0]) as first_im:
            target_size = first_im.size
        anchor_arr: np.ndarray | None = None
        if shot.anchor_image:
            ap = cfg.resolve_path(shot.anchor_image)
            if ap.exists():
                with Image.open(ap) as aim:
                    anchor_arr = np.array(aim.convert("RGB").resize(target_size, Image.Resampling.LANCZOS))

        char_results: dict[str, Any] = {}
        shot_flags: list[str] = []

        for char_lbl, (x0, y0, x1, y1) in char_boxes:
            symmetries: list[float] = []
            drifts: list[float] = []
            sharp_ratios: list[float] = []

            if anchor_arr is not None:
                ref_eye = _crop_eye_band(anchor_arr[y0:y1, x0:x1])
                anchor_compared = True
            else:
                with Image.open(paths[0]) as p0:
                    ref_eye = _crop_eye_band(np.array(p0.convert("RGB"))[y0:y1, x0:x1])
                anchor_compared = False

            ref_sym = _eye_symmetry_score(ref_eye)
            ref_chroma = _eye_dark_chroma_mean(ref_eye)
            ref_cool = _eye_cool_chroma_score(ref_eye)
            ref_sharp = max(1e-3, _eye_edge_energy(ref_eye))

            for p in paths:
                with Image.open(p) as im:
                    arr = np.array(im.convert("RGB"))
                eye = _crop_eye_band(arr[y0:y1, x0:x1])
                symmetries.append(_eye_symmetry_score(eye))
                chroma_drift = float(np.linalg.norm(_eye_dark_chroma_mean(eye) - ref_chroma))
                cool_drift = max(0.0, _eye_cool_chroma_score(eye) - ref_cool)
                drifts.append(max(chroma_drift, cool_drift))
                sharp_ratios.append(_eye_edge_energy(eye) / ref_sharp)

            c_flags: list[str] = []
            min_sym = float(min(symmetries))
            max_drift = float(max(drifts))
            min_sharp = float(min(sharp_ratios))

            if (ref_sym - min_sym) > 0.30 or (ref_sym >= 0.45 and min_sym < 0.25):
                c_flags.append("eye_asymmetry_drop")
            if max_drift > 32.0:
                c_flags.append("eye_color_drift")
            if min_sharp < 0.55:
                c_flags.append("eye_blur_or_smear")

            for fl in c_flags:
                tag = f"{char_lbl}:{fl}"
                if tag not in shot_flags:
                    shot_flags.append(tag)

            char_results[char_lbl] = {
                "bbox": [x0, y0, x1, y1],
                "anchor_compared": anchor_compared,
                "anchor_symmetry": round(ref_sym, 3),
                "min_symmetry": round(min_sym, 3),
                "mean_symmetry": round(float(np.mean(symmetries)), 3),
                "max_iris_color_drift": round(max_drift, 2),
                "min_sharpness_ratio": round(min_sharp, 3),
                "flags": c_flags,
            }

        status = "warn" if shot_flags else "pass"
        if shot_flags:
            flagged_shots.append(shot_id)
        per_shot[shot_id] = {"status": status, "flags": shot_flags, "characters": char_results}

    return {"status": "warn" if flagged_shots else "pass", "flagged_shots": flagged_shots, "shots": per_shot}


def analyze_lip_sync(
    cfg: ProjectConfig,
    shot_frames: list[tuple[str, list[Path]]],
    face_boxes_map: dict[str, list[tuple[str, tuple[int, int, int, int]]]],
    audio_rms: np.ndarray | None,
    ass_intervals: list[tuple[float, float, str]],
) -> dict[str, Any]:
    """Audit audio-to-mouth alignment against speaking segments/voiceover for every non-canonical shot."""
    model_lower = cfg.wangp.model_type.lower()
    is_audio_driven = any(m in model_lower for m in AUDIO_DRIVEN_MODEL_MARKERS)
    lip_sync_mode = "audio_driven" if is_audio_driven else "prompt_only_unaligned"

    shot_by_id = {s.shot_id: s for s in cfg.shots}
    cursor = 0
    per_shot: dict[str, Any] = {}
    flagged_shots: list[str] = []

    for shot_id, paths in shot_frames:
        shot = shot_by_id.get(shot_id)
        if shot is None:
            continue
        start_f = cursor
        end_f = cursor + shot.n_frames
        cursor = end_f
        if shot.mode == "canonical":
            continue

        speaking_flags = [
            _is_speech_at_time(f / cfg.fps, cfg.fps, audio_rms, ass_intervals)
            for f in range(start_f, end_f)
        ]
        speaking_ratio = float(np.mean(speaking_flags)) if speaking_flags else 0.0
        silent_ratio = 1.0 - speaking_ratio

        sampled_abs_frames: list[int] = []
        for p in paths:
            m = re.search(r"_f(\d+)$", p.stem)
            sampled_abs_frames.append(int(m.group(1)) if m else start_f)

        char_boxes = face_boxes_map.get(shot_id, [])
        char_metrics: dict[str, Any] = {}
        shot_flags: list[str] = []

        if not is_audio_driven and speaking_ratio >= 0.25:
            shot_flags.append("unaligned_diffusion_lipsync")

        for char_lbl, (x0, y0, x1, y1) in char_boxes:
            mouth_patches: list[np.ndarray] = []
            for p in paths:
                with Image.open(p) as im:
                    arr = np.array(im.convert("RGB"))
                mouth_patches.append(_crop_mouth_band(arr[y0:y1, x0:x1]).astype(np.float32))

            deltas: list[float] = []
            speech_deltas: list[float] = []
            silent_deltas: list[float] = []
            rms_at_pairs: list[float] = []

            for i in range(1, len(mouth_patches)):
                d = float(np.mean(np.abs(mouth_patches[i] - mouth_patches[i - 1])))
                deltas.append(d)
                mid_f = (sampled_abs_frames[i] + sampled_abs_frames[i - 1]) // 2
                ts = mid_f / float(cfg.fps)
                if _is_speech_at_time(ts, cfg.fps, audio_rms, ass_intervals):
                    speech_deltas.append(d)
                else:
                    silent_deltas.append(d)
                if audio_rms is not None and len(audio_rms) > 0:
                    idx = min(len(audio_rms) - 1, max(0, mid_f))
                    rms_at_pairs.append(float(audio_rms[idx]))

            mean_all = float(np.mean(deltas)) if deltas else 0.0
            mean_sp = float(np.mean(speech_deltas)) if speech_deltas else 0.0
            mean_si = float(np.mean(silent_deltas)) if silent_deltas else 0.0

            corr: float | None = None
            if len(deltas) >= 3 and len(rms_at_pairs) == len(deltas):
                da = np.array(deltas, dtype=np.float32)
                ra = np.array(rms_at_pairs, dtype=np.float32)
                if float(np.std(da)) > 1e-4 and float(np.std(ra)) > 1e-4:
                    corr = float(np.corrcoef(da, ra)[0, 1])

            c_flags: list[str] = []
            if speaking_ratio >= 0.40 and len(char_boxes) == 1 and mean_sp < 3.5:
                c_flags.append("frozen_mouth_during_speech")
            if silent_deltas and speech_deltas and silent_ratio >= 0.20 and mean_si > max(8.0, mean_sp * 1.15):
                c_flags.append("mouth_moving_during_silence")
            if corr is not None and speaking_ratio >= 0.40 and len(char_boxes) == 1 and corr < 0.20:
                c_flags.append("low_audio_mouth_correlation")

            for fl in c_flags:
                tag = f"{char_lbl}:{fl}"
                if tag not in shot_flags:
                    shot_flags.append(tag)

            char_metrics[char_lbl] = {
                "mean_mouth_motion": round(mean_all, 2),
                "mean_mouth_motion_speaking": round(mean_sp, 2),
                "mean_mouth_motion_silent": round(mean_si, 2),
                "audio_mouth_correlation": round(corr, 3) if corr is not None else None,
                "flags": c_flags,
            }

        if (
            speaking_ratio >= 0.40
            and len(char_boxes) >= 2
            and char_metrics
            and all(m["mean_mouth_motion_speaking"] < 3.5 for m in char_metrics.values())
        ):
            shot_flags.append("all_hosts_frozen_mouth_during_speech")

        status = "warn" if shot_flags else "pass"
        if shot_flags:
            flagged_shots.append(shot_id)
        per_shot[shot_id] = {
            "status": status,
            "start_sec": round(start_f / cfg.fps, 3),
            "end_sec": round(end_f / cfg.fps, 3),
            "speaking_ratio": round(speaking_ratio, 3),
            "flags": shot_flags,
            "characters": char_metrics,
        }

    return {
        "lip_sync_mode": lip_sync_mode,
        "model_type": cfg.wangp.model_type,
        "audio_analyzed": audio_rms is not None,
        "captions_analyzed": bool(ass_intervals),
        "status": "warn" if flagged_shots else "pass",
        "flagged_shots": flagged_shots,
        "shots": per_shot,
    }


def build_face_eye_sheets(
    cfg: ProjectConfig,
    shot_frames: list[tuple[str, list[Path]]],
    face_boxes_map: dict[str, list[tuple[str, tuple[int, int, int, int]]]],
    out_dir: Path,
    audio_rms: np.ndarray | None = None,
    ass_intervals: list[tuple[float, float, str]] | None = None,
    rows_per_sheet: int = 4,
    crop_size: int = 300,
    prefix: str = "qa_eyes_sheet",
) -> list[Path]:
    """Assemble anchor-compared zoomed Face/Eye/Mouth contact sheets with SPEAK/SILENT badges."""
    if rows_per_sheet <= 0:
        raise ValueError("rows_per_sheet must be >= 1")
    shot_by_id = {s.shot_id: s for s in cfg.shots}
    intervals = ass_intervals or []

    row_specs: list[tuple[str, Path | None, tuple[int, int, int, int], list[Path]]] = []
    for shot_id, paths in shot_frames:
        shot = shot_by_id.get(shot_id)
        if shot is None or shot.mode == "canonical" or not paths:
            continue
        anchor_path: Path | None = None
        if shot.anchor_image:
            cand = cfg.resolve_path(shot.anchor_image)
            if cand.exists():
                anchor_path = cand
        for char_lbl, bbox in face_boxes_map.get(shot_id, []):
            row_specs.append((f"{shot_id} [{char_lbl}]", anchor_path, bbox, paths))

    if not row_specs:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[Path] = []
    pad = 10
    header_h = 26

    for sheet_idx in range(0, len(row_specs), rows_per_sheet):
        chunk = row_specs[sheet_idx : sheet_idx + rows_per_sheet]
        has_anchor_col = any(a is not None for _, a, _, _ in chunk)
        max_frames = max(len(ps) for _, _, _, ps in chunk)
        cols = max_frames + (1 if has_anchor_col else 0)
        rows = len(chunk)

        canvas_w = cols * crop_size + (cols + 1) * pad
        canvas_h = rows * (crop_size + header_h) + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 26))
        draw = ImageDraw.Draw(canvas)

        for r, (label, anchor_path, bbox, paths) in enumerate(chunk):
            y0 = pad + r * (crop_size + header_h + pad)
            draw.text((pad, y0 + 4), label, fill=(255, 240, 120))
            col_offset = 0

            with Image.open(paths[0]) as ref_im:
                frame_size = ref_im.size

            if has_anchor_col:
                x0 = pad
                if anchor_path is not None:
                    with Image.open(anchor_path) as aim:
                        a_rgb = aim.convert("RGB")
                        if a_rgb.size != frame_size:
                            a_rgb = a_rgb.resize(frame_size, Image.Resampling.LANCZOS)
                        crop = a_rgb.crop(bbox).resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                    canvas.paste(crop, (x0, y0 + header_h))
                draw.rectangle([x0, y0 + header_h, x0 + 78, y0 + header_h + 20], fill=(15, 65, 95))
                draw.text((x0 + 6, y0 + header_h + 4), "ANCHOR", fill=(160, 245, 255))
                col_offset = 1

            for c, p in enumerate(paths):
                x0 = pad + (c + col_offset) * (crop_size + pad)
                with Image.open(p) as raw_im:
                    crop = raw_im.convert("RGB").crop(bbox).resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                canvas.paste(crop, (x0, y0 + header_h))

                f_tag = p.stem.split("_")[-1]
                m = re.search(r"f(\d+)", f_tag)
                abs_f = int(m.group(1)) if m else 0
                ts = abs_f / float(cfg.fps)
                is_sp = _is_speech_at_time(ts, cfg.fps, audio_rms, intervals)

                draw.rectangle([x0, y0 + header_h, x0 + 108, y0 + header_h + 20], fill=(16, 16, 20))
                draw.text((x0 + 5, y0 + header_h + 4), f"{f_tag} {ts:.2f}s", fill=(255, 255, 255))

                badge_text = "SPEAK" if is_sp else "SILENT"
                badge_bg = (22, 115, 58) if is_sp else (95, 72, 24)
                draw.rectangle(
                    [x0 + crop_size - 64, y0 + header_h, x0 + crop_size, y0 + header_h + 20],
                    fill=badge_bg,
                )
                draw.text((x0 + crop_size - 58, y0 + header_h + 4), badge_text, fill=(255, 255, 255))

        out_sheet = out_dir / f"{prefix}_{sheet_idx // rows_per_sheet + 1:02d}.png"
        canvas.save(out_sheet)
        sheet_paths.append(out_sheet)

    return sheet_paths


def analyze_anchor_blink(
    image: Path | np.ndarray,
    n_characters: int = 1,
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
    face_boxes: list[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Detect mid-blink / closed-eye faces in a candidate I2V anchor image."""
    if isinstance(image, Path):
        with Image.open(image) as im:
            arr = np.array(im.convert("RGB"))
    else:
        arr = image

    boxes = (
        face_boxes
        if face_boxes is not None
        else detect_face_boxes(arr, n_characters=n_characters, exclude_boxes=exclude_boxes)
    )
    faces_out: list[dict[str, Any]] = []
    min_openness = 1.0
    any_blink = False

    for x0, y0, x1, y1 in boxes:
        face_rgb = arr[y0:y1, x0:x1]
        eye_band = _crop_eye_band(face_rgb)
        if eye_band.size == 0:
            faces_out.append(
                {
                    "bbox": [x0, y0, x1, y1],
                    "sclera_ratio": 0.0,
                    "dark_iris_ratio": 0.0,
                    "vertical_contrast": 0.0,
                    "openness_score": 0.0,
                    "likely_blink": True,
                }
            )
            min_openness = 0.0
            any_blink = True
            continue

        face_f = face_rgb.astype(np.float32)
        face_luma = 0.299 * face_f[..., 0] + 0.587 * face_f[..., 1] + 0.114 * face_f[..., 2]
        skin_luma = float(np.median(face_luma))

        eb_f = eye_band.astype(np.float32)
        luma = 0.299 * eb_f[..., 0] + 0.587 * eb_f[..., 1] + 0.114 * eb_f[..., 2]
        chroma_span = np.max(eb_f, axis=-1) - np.min(eb_f, axis=-1)

        sclera_mask = (luma >= max(175.0, skin_luma + 10.0)) & (chroma_span <= 45.0)
        sclera_ratio = float(np.mean(sclera_mask))

        dark_iris_mask = luma <= min(95.0, skin_luma - 55.0)
        dark_iris_ratio = float(np.mean(dark_iris_mask))

        vert_contrast = float(np.abs(np.diff(luma, axis=0)).mean()) if luma.shape[0] >= 3 else 0.0

        s_comp = min(1.0, sclera_ratio / 0.08)
        d_comp = min(1.0, dark_iris_ratio / 0.04)
        v_comp = min(1.0, vert_contrast / 12.0)
        openness = 0.55 * s_comp + 0.25 * d_comp + 0.20 * v_comp
        likely_blink = (sclera_ratio < 0.015) or (openness < 0.28)

        min_openness = min(min_openness, openness)
        any_blink = any_blink or likely_blink
        faces_out.append(
            {
                "bbox": [x0, y0, x1, y1],
                "sclera_ratio": round(sclera_ratio, 4),
                "dark_iris_ratio": round(dark_iris_ratio, 4),
                "vertical_contrast": round(vert_contrast, 2),
                "openness_score": round(openness, 3),
                "likely_blink": likely_blink,
            }
        )

    return {
        "status": "warn" if any_blink else "pass",
        "likely_blink": any_blink,
        "min_openness_score": round(min_openness, 3) if faces_out else 0.0,
        "faces": faces_out,
    }


def audit_project_anchors(cfg: ProjectConfig) -> dict[str, Any]:
    """Audit all I2V shot anchor images in a project for mid-blink / closed-eye frames."""
    per_shot: dict[str, Any] = {}
    flagged_shots: list[str] = []

    for shot in cfg.shots:
        if shot.mode != "i2v" or not shot.anchor_image:
            continue
        anchor_path = cfg.resolve_path(shot.anchor_image)
        if not anchor_path.exists():
            continue
        n_chars = min(2, max(1, len(shot.characters)))
        exclude_boxes = [(ov.x0, ov.y0, ov.x1, ov.y1) for ov in shot.overlays]
        res = analyze_anchor_blink(anchor_path, n_characters=n_chars, exclude_boxes=exclude_boxes)
        flags = ["anchor_possible_blink"] if res["likely_blink"] else []
        if flags:
            flagged_shots.append(shot.shot_id)
        per_shot[shot.shot_id] = {
            "anchor_image": str(anchor_path),
            "status": "warn" if flags else "pass",
            "flags": flags,
            "min_openness_score": res["min_openness_score"],
            "faces": res["faces"],
        }

    return {
        "status": "warn" if flagged_shots else "pass",
        "flagged_shots": flagged_shots,
        "shots": per_shot,
    }


def _estimate_zoom_factor(
    img0: Image.Image,
    img1: Image.Image,
    exclude_boxes: list[tuple[float, float, float, float]] | None = None,
) -> float:
    """Estimate center zoom-in scale factor (>= 1.0) from img0 to img1 via multi-scale crop match."""
    target_w = 160
    target_h = max(32, round(target_w * (img0.height / max(1, img0.width))))
    g0 = img0.convert("L").resize((target_w, target_h), Image.Resampling.BILINEAR)
    g1_arr = np.array(
        img1.convert("L").resize((target_w, target_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    g0_base = np.array(g0, dtype=np.float32)

    valid_mask = np.ones((target_h, target_w), dtype=bool)
    if exclude_boxes:
        for rx0, ry0, rx1, ry1 in exclude_boxes:
            mx0 = max(0, int(rx0 * target_w))
            my0 = max(0, int(ry0 * target_h))
            mx1 = min(target_w, int(np.ceil(rx1 * target_w)))
            my1 = min(target_h, int(np.ceil(ry1 * target_h)))
            if mx1 > mx0 and my1 > my0:
                valid_mask[my0:my1, mx0:mx1] = False
        if float(np.mean(valid_mask)) < 0.15:
            valid_mask[:] = True

    base_err = float(np.mean(np.abs(g0_base - g1_arr)[valid_mask]))
    if base_err < 1.5:
        return 1.0

    best_scale = 1.0
    best_err = base_err
    for scale in (1.06, 1.12, 1.18, 1.24, 1.32, 1.40, 1.50):
        cw = max(16, round(target_w / scale))
        ch = max(16, round(target_h / scale))
        x0 = (target_w - cw) // 2
        y0 = (target_h - ch) // 2
        cropped = g0.crop((x0, y0, x0 + cw, y0 + ch)).resize(
            (target_w, target_h), Image.Resampling.BILINEAR
        )
        err = float(np.mean(np.abs(np.array(cropped, dtype=np.float32) - g1_arr)[valid_mask]))
        if err < best_err:
            best_err = err
            best_scale = scale

    # Require a meaningful (>= 15%) error drop over static scale=1.0 to avoid motion false positives.
    if best_scale > 1.0 and best_err <= base_err * 0.85:
        return best_scale
    return 1.0


def analyze_camera_drift(
    cfg: ProjectConfig,
    shot_frames: list[tuple[str, list[Path]]],
    zoom_threshold: float = 1.22,
) -> dict[str, Any]:
    """Detect runaway camera zoom-in drift across sampled frames of each non-canonical shot."""
    shot_by_id = {s.shot_id: s for s in cfg.shots}
    per_shot: dict[str, Any] = {}
    flagged_shots: list[str] = []

    for shot_id, paths in shot_frames:
        shot = shot_by_id.get(shot_id)
        if shot is None or shot.mode == "canonical" or len(paths) < 2:
            continue

        exclude_boxes = [
            (
                max(0.0, (ov.x0 - ov.feather) / max(1, cfg.width)),
                max(0.0, (ov.y0 - ov.feather) / max(1, cfg.height)),
                min(1.0, (ov.x1 + ov.feather) / max(1, cfg.width)),
                min(1.0, (ov.y1 + ov.feather) / max(1, cfg.height)),
            )
            for ov in shot.overlays
        ]

        with Image.open(paths[0]) as im0:
            im0_rgb = im0.convert("RGB")
            check_indices = sorted({len(paths) // 2, len(paths) - 1})
            zooms: list[float] = []
            for idx in check_indices:
                with Image.open(paths[idx]) as im_k:
                    zooms.append(
                        _estimate_zoom_factor(
                            im0_rgb,
                            im_k.convert("RGB"),
                            exclude_boxes=exclude_boxes or None,
                        )
                    )

        max_zoom = max(zooms) if zooms else 1.0
        flags: list[str] = []
        if max_zoom >= zoom_threshold:
            flags.append("runaway_camera_zoom")
            flagged_shots.append(shot_id)

        entry: dict[str, Any] = {
            "status": "warn" if flags else "pass",
            "estimated_zoom_factor": round(max_zoom, 2),
            "flags": flags,
        }
        if flags:
            entry["recommendation"] = "Add 'locked_framing' to shot.prompt_presets"
        per_shot[shot_id] = entry

    return {
        "status": "warn" if flagged_shots else "pass",
        "zoom_threshold": zoom_threshold,
        "flagged_shots": flagged_shots,
        "shots": per_shot,
    }


def analyze_overlay_seams(
    cfg: ProjectConfig,
    shot_frames: list[tuple[str, list[Path]]],
    seam_ratio_threshold: float = 2.6,
) -> dict[str, Any]:
    """Check feathered overlay borders for hard double-edge / bezel seam discontinuities."""
    shot_by_id = {s.shot_id: s for s in cfg.shots}
    per_shot: dict[str, Any] = {}
    flagged_shots: list[str] = []

    for shot_id, paths in shot_frames:
        shot = shot_by_id.get(shot_id)
        if shot is None or shot.mode == "canonical" or not shot.overlays or not paths:
            continue

        sample_indices = sorted({0, len(paths) // 2, len(paths) - 1})
        ov_results: dict[str, Any] = {}
        shot_flags: list[str] = []

        for ov in shot.overlays:
            max_ratio = 0.0
            max_edge_grad = 0.0
            offset = max(6, ov.feather + 4)

            for idx in sample_indices:
                with Image.open(paths[idx]) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (cfg.width, cfg.height):
                        rgb = rgb.resize((cfg.width, cfg.height), Image.Resampling.BILINEAR)
                    gray = np.array(rgb.convert("L"), dtype=np.float32)

                h, w = gray.shape
                # Horizontal edges (top y0, bottom y1)
                for y_edge in (ov.y0, ov.y1):
                    if y_edge - offset < 2 or y_edge + offset >= h - 2:
                        continue
                    xs0, xs1 = max(0, ov.x0 + 4), min(w, ov.x1 - 4)
                    if xs1 <= xs0 + 8:
                        continue
                    seam_g = float(np.mean(np.abs(gray[y_edge + 1, xs0:xs1] - gray[y_edge - 1, xs0:xs1])))
                    in_g = float(
                        np.mean(
                            np.abs(
                                gray[y_edge + offset + 1, xs0:xs1] - gray[y_edge + offset - 1, xs0:xs1]
                            )
                        )
                    )
                    out_g = float(
                        np.mean(
                            np.abs(
                                gray[y_edge - offset + 1, xs0:xs1] - gray[y_edge - offset - 1, xs0:xs1]
                            )
                        )
                    )
                    band_jump = float(
                        np.mean(np.abs(gray[y_edge + offset, xs0:xs1] - gray[y_edge - offset, xs0:xs1]))
                    )
                    expected_ramp = (band_jump / float(ov.feather)) if ov.feather > 0 else 0.0
                    ref_g = max(2.0, 0.5 * (in_g + out_g), expected_ramp)
                    ratio = seam_g / ref_g
                    max_ratio = max(max_ratio, ratio)
                    max_edge_grad = max(max_edge_grad, seam_g)

                # Vertical edges (left x0, right x1)
                for x_edge in (ov.x0, ov.x1):
                    if x_edge - offset < 2 or x_edge + offset >= w - 2:
                        continue
                    ys0, ys1 = max(0, ov.y0 + 4), min(h, ov.y1 - 4)
                    if ys1 <= ys0 + 8:
                        continue
                    seam_g = float(np.mean(np.abs(gray[ys0:ys1, x_edge + 1] - gray[ys0:ys1, x_edge - 1])))
                    in_g = float(
                        np.mean(
                            np.abs(
                                gray[ys0:ys1, x_edge + offset + 1] - gray[ys0:ys1, x_edge + offset - 1]
                            )
                        )
                    )
                    out_g = float(
                        np.mean(
                            np.abs(
                                gray[ys0:ys1, x_edge - offset + 1] - gray[ys0:ys1, x_edge - offset - 1]
                            )
                        )
                    )
                    band_jump = float(
                        np.mean(np.abs(gray[ys0:ys1, x_edge + offset] - gray[ys0:ys1, x_edge - offset]))
                    )
                    expected_ramp = (band_jump / float(ov.feather)) if ov.feather > 0 else 0.0
                    ref_g = max(2.0, 0.5 * (in_g + out_g), expected_ramp)
                    ratio = seam_g / ref_g
                    max_ratio = max(max_ratio, ratio)
                    max_edge_grad = max(max_edge_grad, seam_g)

            ov_flags: list[str] = []
            if max_ratio >= seam_ratio_threshold and max_edge_grad >= 12.0:
                ov_flags.append("overlay_seam_artifact")
                shot_flags.append(f"{ov.name}:overlay_seam_artifact")
            ov_results[ov.name] = {
                "max_seam_ratio": round(max_ratio, 2),
                "max_edge_gradient": round(max_edge_grad, 2),
                "flags": ov_flags,
            }

        if shot_flags:
            flagged_shots.append(shot_id)
        per_shot[shot_id] = {
            "status": "warn" if shot_flags else "pass",
            "flags": shot_flags,
            "overlays": ov_results,
        }

    return {
        "status": "warn" if flagged_shots else "pass",
        "seam_ratio_threshold": seam_ratio_threshold,
        "flagged_shots": flagged_shots,
        "shots": per_shot,
    }


def run_qa_audit(
    config_path: Path,
    video_path: Path,
    out_dir: Path,
    samples_per_shot: int = 6,
    prefix: str = "qa_sheet",
    include_face_crops: bool = True,
) -> dict[str, Any]:
    """Run technical ffprobe audit, eye-integrity zoom sheets, and lip-sync checks for adversarial review."""
    cfg = load_project(config_path)
    meta = probe_video_metadata(video_path)
    expected_frames = sum(s.n_frames for s in cfg.shots)
    v_stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    raw_nb = v_stream.get("nb_frames")
    if isinstance(raw_nb, str) and raw_nb.isdigit():
        actual_frames: int | None = int(raw_nb)
    else:
        try:
            actual_frames = probe_frame_count(video_path)
        except RuntimeError:
            actual_frames = None
    shot_frames = extract_shot_keyframes(cfg, video_path, out_dir / "frames", samples_per_shot=samples_per_shot)
    sheets = build_contact_sheets(shot_frames, out_dir, shots_per_sheet=3, prefix=prefix)
    face_sheets: list[Path] = []
    if include_face_crops:
        face_sheets = build_face_crop_sheets(
            shot_frames,
            out_dir,
            shots_per_sheet=3,
            prefix=f"{prefix}_face",
        )

    ass_path = cfg.resolve_path(cfg.audio.captions_file) if cfg.audio.captions_file else None
    ass_intervals = parse_ass_dialogue_intervals(ass_path)
    audio_rms = extract_audio_rms_per_frame(cfg, video_path, expected_frames)

    audio_activity: list[dict[str, Any]] = []
    if cfg.audio.master_wav:
        wav_path = cfg.resolve_path(cfg.audio.master_wav)
        if wav_path.exists():
            audio_activity = analyze_shot_audio_activity(cfg, wav_path)
    if not audio_activity:
        cursor_f = 0
        for shot in cfg.shots:
            end_f = cursor_f + shot.n_frames
            if audio_rms is not None and cursor_f < len(audio_rms):
                seg = audio_rms[cursor_f : min(len(audio_rms), end_f)]
                mean_rms = float(np.mean(seg)) if seg.size > 0 else 0.0
                active_ratio = float(np.mean(seg >= 0.02)) if seg.size > 0 else 0.0
            else:
                mean_rms = 0.0
                active_ratio = 0.0
            audio_activity.append(
                {
                    "shot_id": shot.shot_id,
                    "mode": shot.mode,
                    "start_sec": round(cursor_f / cfg.fps, 3),
                    "end_sec": round(end_f / cfg.fps, 3),
                    "mean_rms": round(mean_rms, 4),
                    "active_speech_ratio": round(active_ratio, 3),
                    "requires_lip_sync_check": shot.mode != "canonical" and active_ratio >= 0.15,
                }
            )
            cursor_f = end_f

    shot_by_id = {s.shot_id: s for s in cfg.shots}
    face_boxes_map: dict[str, list[tuple[str, tuple[int, int, int, int]]]] = {}
    for shot_id, paths in shot_frames:
        shot = shot_by_id[shot_id]
        if shot.mode != "canonical":
            face_boxes_map[shot_id] = _resolve_shot_face_boxes(cfg, shot, paths)

    eye_sheets: list[Path] = []
    if include_face_crops:
        eye_sheets = build_face_eye_sheets(
            cfg,
            shot_frames,
            face_boxes_map,
            out_dir,
            audio_rms=audio_rms,
            ass_intervals=ass_intervals,
            prefix=f"{prefix}_eyes",
        )

    eye_integrity = analyze_eye_integrity(cfg, shot_frames, face_boxes_map)
    lip_sync = analyze_lip_sync(cfg, shot_frames, face_boxes_map, audio_rms, ass_intervals)
    anchor_quality = audit_project_anchors(cfg)
    camera_drift = analyze_camera_drift(cfg, shot_frames)
    overlay_seams = analyze_overlay_seams(cfg, shot_frames)

    report: dict[str, Any] = {
        "video": str(video_path),
        "expected_frames": expected_frames,
        "actual_frames": actual_frames,
        "frame_count_match": actual_frames == expected_frames,
        "expected_duration_sec": round(expected_frames / cfg.fps, 3),
        "metadata": meta,
        "sheets": [str(s) for s in sheets],
        "face_crop_sheets": [str(s) for s in face_sheets],
        "eye_sheets": [str(s) for s in eye_sheets],
        "audio_speech_activity": audio_activity,
        "anchor_quality": anchor_quality,
        "eye_integrity": eye_integrity,
        "lip_sync": lip_sync,
        "camera_drift": camera_drift,
        "overlay_seams": overlay_seams,
        "adversarial_checklist": ADVERSARIAL_CHECKLIST,
    }
    (out_dir / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate adversarial QA full-frame + eye/lip crop contact sheets and probe video."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--prefix", default="qa_sheet")
    parser.add_argument("--no-face-crops", action="store_true")
    args = parser.parse_args()

    report = run_qa_audit(
        args.config,
        args.video,
        args.out_dir,
        samples_per_shot=args.samples,
        prefix=args.prefix,
        include_face_crops=not args.no_face_crops,
    )
    print(json.dumps(report, indent=2))
