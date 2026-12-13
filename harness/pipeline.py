"""Unified CLI orchestrator overlapping Track A (GPU WanGP) and Track B (CPU overlays)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.compositor import compose_project
from harness.graphics_cpu import prepare_graphics_assets
from harness.ingest import ingest_raw_video
from harness.qa import run_qa_audit
from harness.schema import load_project, validate_project
from harness.smooth_gpu import run_wangp_queue, write_wangp_queue


def _cmd_ingest(args: argparse.Namespace) -> None:
    splits = [float(x.strip()) for x in args.splits.split(",") if x.strip()] if args.splits else None
    out_cfg = ingest_raw_video(
        video_path=Path(args.video),
        project_id=args.project_id,
        out_dir=Path(args.out_dir),
        splits=splits,
        scene_threshold=args.scene_threshold,
        style_bible=args.style_bible,
        avoid_blink=not args.no_avoid_blink,
    )
    print(f"Created generic project config: {out_cfg}")


def _cmd_plan(args: argparse.Namespace) -> None:
    cfg = load_project(Path(args.config))
    errors = validate_project(cfg, check_files=not args.no_file_check)
    if errors:
        raise ValueError("Project validation failed:\n- " + "\n- ".join(errors))

    shot_filter = set(args.shots) if args.shots else None
    queue_path = Path(args.out) if args.out else (cfg.output_dir / f"{cfg.project_id}_queue.json")
    tasks = write_wangp_queue(cfg, queue_path, shot_filter=shot_filter, seed_offset=args.seed_offset)
    print(f"Validated {len(cfg.shots)} shot(s); wrote {len(tasks)} WanGP task(s) to {queue_path}")


def _cmd_run(args: argparse.Namespace) -> None:
    cfg = load_project(Path(args.config))
    errors = validate_project(cfg, check_files=True)
    if errors:
        raise ValueError("Project validation failed:\n- " + "\n- ".join(errors))

    work_dir = cfg.output_dir.resolve()
    shots_dir = work_dir / "shots"
    queue_path = work_dir / f"{cfg.project_id}_queue.json"
    shot_filter = set(args.shots) if args.shots else None
    tasks = write_wangp_queue(cfg, queue_path, shot_filter=shot_filter, seed_offset=args.seed_offset)

    # Overlap Track A (GPU WanGP) and Track B (CPU masks/captions) concurrently.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_cpu = pool.submit(prepare_graphics_assets, cfg, work_dir)
        fut_gpu = None
        if not args.skip_gpu and tasks:
            fut_gpu = pool.submit(run_wangp_queue, cfg, queue_path, shots_dir, args.dry_run)

        mask_map = fut_cpu.result()
        if fut_gpu is not None:
            fut_gpu.result()

    if args.dry_run or args.skip_compose:
        print("Pipeline stopped before composition (--dry-run or --skip-compose).")
        return

    outputs = compose_project(cfg, shots_dir=shots_dir, work_dir=work_dir, mask_map=mask_map)
    for key, path in outputs.items():
        print(f"Output [{key}]: {path}")


def _cmd_compose(args: argparse.Namespace) -> None:
    cfg = load_project(Path(args.config))
    errors = validate_project(cfg, check_files=True)
    if errors:
        raise ValueError("Project validation failed:\n- " + "\n- ".join(errors))

    work_dir = cfg.output_dir.resolve()
    shots_dir = Path(args.shots_dir).resolve() if args.shots_dir else (work_dir / "shots")
    mask_map = prepare_graphics_assets(cfg, work_dir)
    outputs = compose_project(cfg, shots_dir=shots_dir, work_dir=work_dir, mask_map=mask_map)
    for key, path in outputs.items():
        print(f"Output [{key}]: {path}")


def _cmd_qa(args: argparse.Namespace) -> None:
    report = run_qa_audit(
        config_path=Path(args.config),
        video_path=Path(args.video),
        out_dir=Path(args.out_dir),
        samples_per_shot=args.samples,
        prefix=args.prefix,
        include_face_crops=not args.no_face_crops,
    )
    print(
        f"QA audit complete: frame_count_match={report['frame_count_match']}, "
        f"anchors={report['anchor_quality']['status']}, "
        f"eyes={report['eye_integrity']['status']}, "
        f"camera={report['camera_drift']['status']}, "
        f"seams={report['overlay_seams']['status']}, "
        f"lip_sync={report['lip_sync']['status']}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m harness.pipeline",
        description="Generic 3D-to-human-like video smoothing & overlapping motion-graphics harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Split a raw 3D video into shots + project.json")
    p_ingest.add_argument("--video", required=True, help="Path to raw 3D .mp4 video")
    p_ingest.add_argument("--project-id", required=True, help="Slug for the new project")
    p_ingest.add_argument("--out-dir", required=True, help="Directory for anchors and project.json")
    p_ingest.add_argument("--splits", default=None, help="Comma-separated cut timestamps in seconds")
    p_ingest.add_argument("--scene-threshold", type=float, default=0.35, help="FFmpeg scene cut threshold")
    p_ingest.add_argument(
        "--style-bible",
        default="Clean stylized 3D animation, natural human-like motion, smooth lighting.",
        help="Global style prompt",
    )
    p_ingest.add_argument(
        "--no-avoid-blink",
        action="store_true",
        help="Disable multi-candidate open-eye anchor selection",
    )
    p_ingest.set_defaults(func=_cmd_ingest)

    p_plan = sub.add_parser("plan", help="Validate project.json and generate WanGP CLI queue")
    p_plan.add_argument("--config", required=True, help="Path to project.json")
    p_plan.add_argument("--shots", nargs="+", default=None, help="Optional subset of shot_ids")
    p_plan.add_argument("--seed-offset", type=int, default=0, help="Add offset to shot seeds")
    p_plan.add_argument("--out", default=None, help="Optional output queue JSON path")
    p_plan.add_argument("--no-file-check", action="store_true", help="Skip checking asset file existence")
    p_plan.set_defaults(func=_cmd_plan)

    p_run = sub.add_parser("run", help="Run overlapping Track A (GPU) + Track B (CPU) + Compositor")
    p_run.add_argument("--config", required=True, help="Path to project.json")
    p_run.add_argument("--shots", nargs="+", default=None, help="Optional subset of shot_ids to render")
    p_run.add_argument("--seed-offset", type=int, default=0, help="Add offset to shot seeds")
    p_run.add_argument("--dry-run", action="store_true", help="Validate WanGP queue without rendering")
    p_run.add_argument("--skip-gpu", action="store_true", help="Skip Track A WanGP rendering")
    p_run.add_argument("--skip-compose", action="store_true", help="Skip final FFmpeg composition")
    p_run.set_defaults(func=_cmd_run)

    p_comp = sub.add_parser("compose", help="Run Track B (CPU overlays) + Compositor only")
    p_comp.add_argument("--config", required=True, help="Path to project.json")
    p_comp.add_argument("--shots-dir", default=None, help="Override directory containing rendered shots")
    p_comp.set_defaults(func=_cmd_compose)

    p_qa = sub.add_parser("qa", help="Run adversarial QA audit (anchors, eyes, camera, seams, lip-sync)")
    p_qa.add_argument("--config", required=True, help="Path to project.json")
    p_qa.add_argument("--video", required=True, help="Path to rendered MP4 video")
    p_qa.add_argument("--out-dir", required=True, help="Directory for QA contact sheets and qa_report.json")
    p_qa.add_argument("--samples", type=int, default=6, help="Sampled frames per shot")
    p_qa.add_argument("--prefix", default="qa_sheet", help="Contact sheet filename prefix")
    p_qa.add_argument("--no-face-crops", action="store_true", help="Skip zoomed face/eye sheets")
    p_qa.set_defaults(func=_cmd_qa)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
