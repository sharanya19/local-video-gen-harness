"""Build WanGP CLI queue JSON for recreating ai-ep13-gpt63-astra-skips-warnings.

Uses Wan2.2 TextImage2Video FastWan 5B (ti2v_2_2_fastwan) in Image-to-Video (I2V)
mode anchored to each shot's canonical Blender keyframe so Byte's jet-black
chin-length bob haircut, Dev's amber glasses & Sunset Copper hoodie, and the
GLITCH & KNOW newsroom desk/monitors remain consistent across all 8 shots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EPISODE_DIR = Path(r"C:\Users\sharanya\Desktop\Nikesh\episodes\ai-ep13-gpt63-astra-skips-warnings")
QA_GATE1_DIR = EPISODE_DIR / "qa_gate1"
BLENDER_SHOT_PLAN = EPISODE_DIR / "audio" / "blender_shot_plan.json"
DEFAULT_OUT_DIR = Path(r"C:\Users\sharanya\Desktop\Nikesh\local-video-gen\outputs\ai-ep13-recreation")

BYTE_DESC = (
    "stylized 3D animated female news anchor Byte with sleek chin-length jet-black "
    "side-parted bob hair, dark brown eyes, no glasses, dark navy blazer over pale yellow top "
    "and thin gold necklace, bare hands only"
)
DEV_DESC = (
    "stylized 3D animated male co-host Dev with styled dark brown hair swept up, "
    "rectangular amber glasses, subtle stubble, bright orange Sunset Copper hoodie, bare hands only"
)
STUDIO_DESC = (
    "daylight editorial 3D newsroom studio, soft cool-grey architectural panels, "
    "clean Pixar/Blender EEVEE lighting, smooth 24fps animation, zero distortion"
)

SHOT_SPECS = [
    {
        "shot_id": "shot_01_hook_astra",
        "keyframe": "frame_0068.png",
        "video_length": 73,
        "seed": 1311,
        "prompt": (
            f"Empty {STUDIO_DESC} with zero people and zero hands. Smooth subtle broadcast camera "
            f"push-in toward the floating white editorial monitor card centered on screen. "
            f"Clean soft architectural lighting, steady crisp frame, no objects entering frame."
        ),
    },
    {
        "shot_id": "shot_02_nearly_one_in_three",
        "keyframe": "frame_0108.png",
        "video_length": 73,
        "seed": 1322,
        "prompt": (
            f"Medium two-shot behind the white curved GLITCH & KNOW anchor desk in a {STUDIO_DESC}. "
            f"Keep the blue GLITCH & KNOW desk nameplate crisp and accurately spelled. "
            f"On the left, {BYTE_DESC} listens attentively with a subtle concerned nod and slight eye blink. "
            f"On the right, {DEV_DESC} speaks deadpan with a skeptical raised eyebrow, talking naturally "
            f"and gesturing subtly with his right hand. Slow gentle broadcast camera push-in."
        ),
    },
    {
        "shot_id": "shot_03_respecting_warnings",
        "keyframe": "frame_0185.png",
        "video_length": 85,
        "seed": 1303,
        "prompt": (
            f"Solo medium shot behind the anchor desk beneath the upper editorial news monitor in a {STUDIO_DESC}. "
            f"{BYTE_DESC} speaks urgently and disapprovingly to camera, expressive mouth movement, natural "
            f"head tilt, blinking, and crisp hand gestures while explaining the system card data. "
            f"Keep the upper monitor steady and legible. Slow smooth broadcast push-in."
        ),
    },
    {
        "shot_id": "shot_04_agentreplay",
        "keyframe": "frame_0264.png",
        "video_length": 73,
        "seed": 1304,
        "prompt": (
            f"Solo medium shot behind the anchor desk beneath the upper editorial news monitor in a {STUDIO_DESC}. "
            f"{DEV_DESC} speaks seriously with a furrowed brow, talking naturally to camera and gesturing "
            f"with both hands to emphasize doubling error rates. Keep the upper monitor steady and legible. "
            f"Slow smooth broadcast push-in."
        ),
    },
    {
        "shot_id": "shot_05_mysql_risk",
        "keyframe": "frame_0349.png",
        "video_length": 101,
        "seed": 1325,
        "prompt": (
            f"Medium close-up behind the anchor desk in a {STUDIO_DESC}. {BYTE_DESC} leans slightly forward "
            f"with an urgent concerned expression, dark brown eyes unchanged, speaking clearly to camera with "
            f"expressive lip motion, natural eye blinks, and measured hand gestures warning about database risk. "
            f"Slow gentle push-in."
        ),
    },
    {
        "shot_id": "shot_06_motive",
        "keyframe": "frame_0432.png",
        "video_length": 69,
        "seed": 1316,
        "prompt": (
            f"Steady medium close-up behind the anchor desk in a {STUDIO_DESC}, zero jump cuts. "
            f"{DEV_DESC} speaks calmly to camera with a skeptical eyebrow raise and gentle subtle "
            f"hand gestures without sudden camera jumps."
        ),
    },
    {
        "shot_id": "shot_07_caveat_low_sev",
        "keyframe": "frame_0511.png",
        "video_length": 89,
        "seed": 1307,
        "prompt": (
            f"Solo medium shot behind the anchor desk beneath the upper editorial news monitor in a {STUDIO_DESC}. "
            f"{BYTE_DESC} speaks calmly and analytically to camera, reassuring hand gestures, subtle head movement "
            f"and natural blinks while giving the low-severity caveat. Keep the upper monitor steady and legible. "
            f"Slow smooth broadcast push-in."
        ),
    },
    {
        "shot_id": "shot_08_punchline",
        "keyframe": "frame_0589.png",
        "video_length": 69,
        "seed": 1308,
        "prompt": (
            f"Final medium two-shot behind the GLITCH & KNOW anchor desk in a {STUDIO_DESC}. "
            f"On the left, {BYTE_DESC} holds a dry deadpan half-lidded expression with a slight glance toward Dev. "
            f"On the right, {DEV_DESC} delivers the closing punchline with a wry skeptical brow raise and "
            f"emphatic hand gesture. Slow smooth broadcast push-in."
        ),
    },
]

NEGATIVE_PROMPT = (
    "blonde hair, yellow hair, ponytail, bun, hair color change, morphing face, extra fingers, "
    "held props, tablet, phone, microphone, glasses on female anchor, blurry text, flickering, "
    "warping geometry, low quality, artifacts"
)


def build_task(spec: dict, resolution: str) -> dict:
    keyframe_path = QA_GATE1_DIR / spec["keyframe"]
    if not keyframe_path.is_file():
        raise FileNotFoundError(f"Missing canonical keyframe: {keyframe_path}")

    return {
        "model_type": "ti2v_2_2_fastwan",
        "prompt": spec["prompt"],
        "negative_prompt": NEGATIVE_PROMPT,
        "image_mode": 0,
        "image_prompt_type": "S",
        "image_start": str(keyframe_path),
        "resolution": resolution,
        "video_length": spec["video_length"],
        "num_inference_steps": 3,
        "guidance_scale": 1,
        "flow_shift": 3,
        "seed": spec["seed"],
        "batch_size": 1,
        "repeat_generation": 1,
        "output_filename": spec["shot_id"],
    }


def validate_specs_against_plan(specs: list[dict]) -> None:
    if not BLENDER_SHOT_PLAN.is_file():
        raise FileNotFoundError(f"Missing shot plan: {BLENDER_SHOT_PLAN}")
    plan_by_id = {
        s["shot_id"]: int(s["end_frame"]) - int(s["start_frame"]) + 1
        for s in json.loads(BLENDER_SHOT_PLAN.read_text(encoding="utf-8"))
    }
    for spec in specs:
        sid = spec["shot_id"]
        if sid not in plan_by_id:
            raise ValueError(f"Shot {sid!r} not found in {BLENDER_SHOT_PLAN}")
        req = plan_by_id[sid]
        vlen = int(spec["video_length"])
        if vlen < req:
            raise ValueError(f"Shot {sid!r} video_length={vlen} < required {req} frames")
        if (vlen - 1) % 4 != 0:
            raise ValueError(f"Shot {sid!r} video_length={vlen} must satisfy 4k+1 for Wan2.2")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate WanGP queue JSON for ep13 recreation.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument(
        "--shots",
        nargs="+",
        default=None,
        help="Optional subset of shot_ids to include (overrides --mode).",
    )
    parser.add_argument("--resolution", default="480x832")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "ep13_queue.json")
    args = parser.parse_args()

    if args.shots:
        by_id = {s["shot_id"]: s for s in SHOT_SPECS}
        missing = [sid for sid in args.shots if sid not in by_id]
        if missing:
            raise ValueError(f"Unknown shot_id(s): {missing}")
        specs = [by_id[sid] for sid in args.shots]
    else:
        specs = [SHOT_SPECS[1]] if args.mode == "pilot" else SHOT_SPECS

    validate_specs_against_plan(specs)
    tasks = [build_task(spec, args.resolution) for spec in specs]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    print(f"Wrote {len(tasks)} task(s) to {args.out}")


if __name__ == "__main__":
    main()
