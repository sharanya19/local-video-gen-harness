"""Assemble WanGP-rendered ep13 shots with exact timing, master audio, and kinetic captions."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

EPISODE_DIR = Path(r"C:\Users\sharanya\Desktop\Nikesh\episodes\ai-ep13-gpt63-astra-skips-warnings")
BLENDER_SHOT_PLAN = EPISODE_DIR / "audio" / "blender_shot_plan.json"
MASTER_AUDIO = EPISODE_DIR / "audio" / "master_mix.wav"
CAPTIONS_ASS = EPISODE_DIR / "audio" / "captions.ass"
DEFAULT_WORK_DIR = Path(r"C:\Users\sharanya\Desktop\Nikesh\local-video-gen\outputs\ai-ep13-recreation")

MONITOR_SHOT_IDS = {
    "shot_03_respecting_warnings",
    "shot_04_agentreplay",
    "shot_07_caveat_low_sev",
}


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(">>", " ".join(cmd))
    res = subprocess.run(cmd, check=False, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def probe_frame_count(video_path: Path) -> int:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip().isdigit():
        raise RuntimeError(f"Failed to probe frame count for {video_path}: {res.stderr.strip()}")
    return int(res.stdout.strip())


def write_monitor_mask(mask_path: Path, width: int = 1080, height: int = 1920) -> Path:
    """Create a feathered 1080x1920 alpha mask covering the upper editorial monitor bezel.

    Opaque inside x=[104..976], y=[114..634], linearly feathering to 0 over 8px on each edge
    so it clears Dev's/Byte's hair (y >= 648) while hiding 480p diffusion monitor text garbling.
    """
    x0, x1 = 104, 976
    y0, y1 = 114, 634
    feather = 8

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)

    alpha_x = np.clip(np.minimum((xs - (x0 - feather)) / feather, ((x1 + feather) - xs) / feather), 0.0, 1.0)
    alpha_y = np.clip(np.minimum((ys - (y0 - feather)) / feather, ((y1 + feather) - ys) / feather), 0.0, 1.0)
    mask = np.round(np.outer(alpha_y, alpha_x) * 255.0).astype(np.uint8)
    Image.fromarray(mask).save(mask_path)
    return mask_path


def find_shot_clip(shots_dir: Path, shot_id: str) -> Path:
    candidates = sorted(
        [p for p in shots_dir.glob("*.mp4") if shot_id in p.stem],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No rendered clip found for {shot_id} in {shots_dir}")
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble WanGP ep13 shots into final 9:16 Short.")
    parser.add_argument("--shots-dir", type=Path, default=DEFAULT_WORK_DIR / "shots")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--hybrid-hook",
        action="store_true",
        default=True,
        help="Use crisp canonical frames 1..72 for shot_01 (text-only hero card) to avoid 480p diffusion text garbling.",
    )
    parser.add_argument(
        "--no-hybrid-hook",
        dest="hybrid_hook",
        action="store_false",
        help="Use WanGP-rendered shot_01 instead of canonical frames 1..72.",
    )
    parser.add_argument(
        "--hybrid-monitors",
        action="store_true",
        default=True,
        help="Composite crisp canonical upper System Card monitors over WanGP character animation on shots 3, 4, and 7.",
    )
    parser.add_argument(
        "--no-hybrid-monitors",
        dest="hybrid_monitors",
        action="store_false",
        help="Use raw WanGP upper monitors without canonical card compositing.",
    )
    args = parser.parse_args()

    shots_dir = args.shots_dir.resolve()
    out_dir = args.out_dir.resolve()

    plan = json.loads(BLENDER_SHOT_PLAN.read_text(encoding="utf-8"))
    norm_dir = out_dir / "normalized_shots"
    norm_dir.mkdir(parents=True, exist_ok=True)
    frames_pattern = EPISODE_DIR / "frames" / "frame_%04d.jpg"
    monitor_mask = write_monitor_mask(norm_dir / "monitor_mask.png") if args.hybrid_monitors else None

    concat_lines: list[str] = []
    total_frames = 0

    for shot in plan:
        shot_id = shot["shot_id"]
        start_f = int(shot["start_frame"])
        end_f = int(shot["end_frame"])
        n_frames = end_f - start_f + 1
        total_frames += n_frames

        dst = norm_dir / f"{shot_id}_norm.mp4"

        if args.hybrid_hook and shot_id == "shot_01_hook_astra":
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    "24",
                    "-start_number",
                    str(start_f),
                    "-i",
                    str(frames_pattern),
                    "-frames:v",
                    str(n_frames),
                    "-vf",
                    "scale=1080:1920:flags=lanczos,format=yuv420p",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-r",
                    "24",
                    str(dst),
                ]
            )
        elif args.hybrid_monitors and shot_id in MONITOR_SHOT_IDS and monitor_mask is not None:
            src = find_shot_clip(shots_dir, shot_id)
            filter_complex = (
                f"[0:v]fps=24,scale=1080:1920:flags=lanczos,"
                f"trim=start_frame=0:end_frame={n_frames},setpts=PTS-STARTPTS[base];"
                f"[1:v]scale=1080:1920:flags=lanczos,format=rgb24[mon];"
                f"[2:v]format=gray[mask];"
                f"[mon][mask]alphamerge[mon_rgba];"
                f"[base][mon_rgba]overlay=0:0:shortest=1,format=yuv420p[out]"
            )
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-framerate",
                    "24",
                    "-start_number",
                    str(start_f),
                    "-i",
                    str(frames_pattern),
                    "-loop",
                    "1",
                    "-i",
                    str(monitor_mask),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[out]",
                    "-frames:v",
                    str(n_frames),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-r",
                    "24",
                    str(dst),
                ]
            )
        else:
            src = find_shot_clip(shots_dir, shot_id)
            vf = (
                f"fps=24,"
                f"scale=1080:1920:flags=lanczos,"
                f"trim=start_frame=0:end_frame={n_frames},"
                f"setpts=PTS-STARTPTS,"
                f"format=yuv420p"
            )
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-vf",
                    vf,
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-r",
                    "24",
                    str(dst),
                ]
            )

        actual_frames = probe_frame_count(dst)
        if actual_frames != n_frames:
            raise RuntimeError(
                f"Frame count mismatch for {shot_id}: expected {n_frames}, got {actual_frames} in {dst}"
            )
        concat_lines.append(f"file '{dst.as_posix()}'")

    concat_file = out_dir / "concat_list.txt"
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    video_only = out_dir / "ep13_video_only.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(video_only),
        ]
    )

    clean_out = out_dir / "ai-ep13-gpt63-astra-recreation_clean.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_only),
            "-i",
            str(MASTER_AUDIO),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(clean_out),
        ]
    )

    # Copy captions.ass locally with a simple filename to avoid Windows colon-escaping issues in libass
    local_ass = out_dir / "captions.ass"
    shutil.copy2(CAPTIONS_ASS, local_ass)

    final_out = out_dir / "ai-ep13-gpt63-astra-recreation_final.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(clean_out),
            "-vf",
            "ass=captions.ass",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(final_out),
        ],
        cwd=out_dir,
    )

    print(f"Assembled {len(plan)} shots ({total_frames} frames @ 24fps)")
    print(f"Clean master: {clean_out}")
    print(f"Final captioned Short: {final_out}")


if __name__ == "__main__":
    main()
