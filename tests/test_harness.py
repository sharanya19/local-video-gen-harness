"""Unit and FFmpeg integration tests for the generic video smoothing & overlay harness."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from harness.compositor import compose_project, probe_frame_count, run_ffmpeg
from harness.graphics_cpu import prepare_graphics_assets, write_feathered_mask
from harness.ingest import ingest_raw_video
from harness.schema import (
    OverlayRegion,
    ProjectConfig,
    ShotConfig,
    load_project,
    next_wan_frame_count,
    validate_project,
)
from harness.smooth_gpu import write_wangp_queue


class TestHarness(unittest.TestCase):
    def test_next_wan_frame_count_rule(self) -> None:
        self.assertEqual(next_wan_frame_count(10), 49)
        self.assertEqual(next_wan_frame_count(49), 49)
        self.assertEqual(next_wan_frame_count(50), 53)
        self.assertEqual(next_wan_frame_count(72), 73)
        self.assertEqual(next_wan_frame_count(81), 81)

    def test_example_project_config_validates_schema(self) -> None:
        example_cfg = Path(__file__).resolve().parent.parent / "configs" / "example_project.json"
        cfg = load_project(example_cfg)
        errors = validate_project(cfg, check_files=False)
        self.assertEqual(errors, [])

    def test_validate_project_catches_invalid_rules(self) -> None:
        cfg = ProjectConfig(
            project_id="bad-test",
            output_dir=Path("outputs/bad"),
            width=1080,
            height=1920,
            fps=24,
            characters={"a": "char a"},
            shots=[
                ShotConfig(
                    shot_id="s1",
                    n_frames=60,
                    mode="i2v",
                    anchor_image=None,
                    characters=["missing_char"],
                    wan_video_length=62,  # violates 4k+1
                    overlays=[
                        OverlayRegion(
                            name="oob",
                            source_type="image",
                            source_path="x.png",
                            x0=0,
                            y0=0,
                            x1=2000,  # out of bounds
                            y1=500,
                            feather=4,
                        )
                    ],
                )
            ],
        )
        errors = validate_project(cfg, check_files=False)
        joined = "\n".join(errors)
        self.assertIn("unknown character", joined)
        self.assertIn("4k+1", joined)
        self.assertIn("requires anchor_image", joined)
        self.assertIn("out of bounds", joined)

    def test_feathered_mask_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mask_path = Path(tmp) / "mask.png"
            region = OverlayRegion(
                name="card",
                source_type="image",
                source_path="unused.png",
                x0=20,
                y0=30,
                x1=80,
                y1=90,
                feather=8,
            )
            write_feathered_mask(mask_path, width=120, height=160, region=region)
            arr = np.array(Image.open(mask_path))
            self.assertEqual(arr.shape, (160, 120))
            self.assertEqual(int(arr[60, 50]), 255)  # center opaque
            self.assertEqual(int(arr[5, 5]), 0)  # outside transparent
            self.assertEqual(int(arr[150, 110]), 0)  # outside transparent
            self.assertTrue(0 < int(arr[60, 16]) < 255)  # feathered left edge

    def test_write_wangp_queue_filters_and_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            anchor = tmp_dir / "anchor.png"
            Image.new("RGB", (64, 64), (100, 150, 200)).save(anchor)
            cfg = ProjectConfig(
                project_id="qtest",
                output_dir=tmp_dir / "out",
                base_dir=tmp_dir,
                style_bible="Stylized 3D.",
                characters={"alice": "Black bob hair."},
                shots=[
                    ShotConfig(
                        shot_id="s1_canon",
                        n_frames=24,
                        mode="canonical",
                        canonical_source_type="image",
                        canonical_source_path="anchor.png",
                    ),
                    ShotConfig(
                        shot_id="s2_i2v",
                        n_frames=48,
                        mode="i2v",
                        anchor_image="anchor.png",
                        characters=["alice"],
                        motion_prompt="Subtle nod.",
                        seed=100,
                    ),
                    ShotConfig(
                        shot_id="s3_i2v",
                        n_frames=48,
                        mode="i2v",
                        anchor_image="anchor.png",
                        characters=["alice"],
                        motion_prompt="Hand wave.",
                        seed=200,
                    ),
                ],
            )
            q_path = tmp_dir / "queue.json"
            tasks = write_wangp_queue(cfg, q_path, shot_filter={"s3_i2v"}, seed_offset=25)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["output_filename"], "s3_i2v.mp4")
            self.assertEqual(tasks[0]["seed"], 225)
            self.assertEqual(tasks[0]["image_prompt_type"], "S")
            self.assertIn("Black bob hair.", tasks[0]["prompt"])
            self.assertEqual(len(json.loads(q_path.read_text(encoding="utf-8"))), 1)

    def test_ingest_and_compose_end_to_end_with_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_mp4 = tmp_dir / "raw_3d.mp4"
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=2.0:size=320x480:rate=24",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(raw_mp4),
                ]
            )

            ingest_out = tmp_dir / "ingested"
            cfg_path = ingest_raw_video(
                video_path=raw_mp4,
                project_id="synth-test",
                out_dir=ingest_out,
                splits=[1.0],
            )
            cfg = load_project(cfg_path)
            self.assertEqual(len(cfg.shots), 2)
            self.assertEqual(validate_project(cfg, check_files=True), [])

            # Add a feathered overlay to shot_02 and simulate rendered WanGP clips
            overlay_png = tmp_dir / "card.png"
            Image.new("RGB", (320, 480), (240, 240, 240)).save(overlay_png)
            cfg.shots[0].mode = "canonical"
            cfg.shots[0].canonical_source_type = "image"
            cfg.shots[0].canonical_source_path = cfg.shots[0].anchor_image
            cfg.shots[1].overlays = [
                OverlayRegion(
                    name="top_card",
                    source_type="image",
                    source_path=str(overlay_png),
                    x0=20,
                    y0=20,
                    x1=300,
                    y1=140,
                    feather=6,
                )
            ]

            shots_dir = ingest_out / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            fake_s2 = shots_dir / "2026_seed1002_shot_02.mp4"
            run_ffmpeg(["ffmpeg", "-y", "-i", str(raw_mp4), "-c", "copy", str(fake_s2)])

            # Mux a slightly shorter WAV (1.99s vs 2.00s video) to verify no B-frame truncation
            wav_path = tmp_dir / "short_audio.wav"
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                    "-t",
                    "1.99",
                    str(wav_path),
                ]
            )
            cfg.audio.master_wav = str(wav_path)

            mask_map = prepare_graphics_assets(cfg, ingest_out)
            outputs = compose_project(cfg, shots_dir=shots_dir, work_dir=ingest_out, mask_map=mask_map)
            self.assertTrue(outputs["clean"].exists())
            total_expected = sum(s.n_frames for s in cfg.shots)
            self.assertEqual(probe_frame_count(outputs["clean"]), total_expected)

            # Verify adversarial QA contact sheet extraction works end-to-end
            from harness.qa import build_contact_sheets, run_qa_audit

            qa_report = run_qa_audit(cfg_path, outputs["clean"], tmp_dir / "qa_out", samples_per_shot=4)
            self.assertEqual(qa_report["expected_frames"], total_expected)
            self.assertEqual(qa_report["actual_frames"], total_expected)
            self.assertTrue(qa_report["frame_count_match"])
            self.assertEqual(len(qa_report["sheets"]), 1)
            self.assertTrue(Path(qa_report["sheets"][0]).exists())
            self.assertEqual(build_contact_sheets([], tmp_dir / "qa_empty"), [])
            with self.assertRaises(ValueError):
                build_contact_sheets([], tmp_dir / "qa_empty", shots_per_sheet=0)
            self.assertTrue((tmp_dir / "qa_out" / "qa_report.json").exists())

    def test_qa_eye_integrity_and_lip_sync_detectors(self) -> None:
        from harness.qa import (
            analyze_eye_integrity,
            analyze_lip_sync,
            build_face_eye_sheets,
            detect_face_boxes,
            parse_ass_dialogue_intervals,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ass_path = tmp_dir / "captions.ass"
            ass_path.write_text(
                "[Events]\n"
                "Dialogue: 0,0:00:00.50,0:00:01.75,ShortsHook,,0,0,0,,{\\c&H00FFFF&}Hello{\\c} world\n",
                encoding="utf-8",
            )
            intervals = parse_ass_dialogue_intervals(ass_path)
            self.assertEqual(len(intervals), 1)
            self.assertEqual(intervals[0][2], "Hello world")
            self.assertEqual(parse_ass_dialogue_intervals(tmp_dir / "missing.ass"), [])

            # Face detector excludes overlay boxes and does not let neck/chest pull face crop downward
            canvas = np.full((400, 300, 3), 220, dtype=np.uint8)
            canvas[20:120, 40:260] = (225, 190, 165)  # upper monitor (excluded)
            canvas[160:220, 120:180] = (220, 175, 150)  # face (60x60)
            canvas[220:260, 142:158] = (220, 175, 150)  # narrow neck
            canvas[260:340, 90:210] = (220, 175, 150)  # lower hands/chest
            boxes = detect_face_boxes(canvas, n_characters=1, exclude_boxes=[(30, 10, 270, 130)])
            self.assertEqual(len(boxes), 1)
            self.assertGreaterEqual(boxes[0][1], 130)
            self.assertLessEqual(boxes[0][3], 280)

            def make_face(
                eye_rgb: tuple[int, int, int],
                wink: bool = False,
                shade: int = 0,
            ) -> Image.Image:
                skin = tuple(max(0, min(255, c + shade)) for c in (220, 180, 155))
                arr = np.full((200, 200, 3), skin, dtype=np.uint8)
                arr[65:90, 50:80] = (245, 245, 245)
                iris = tuple(max(0, min(255, c + shade)) for c in eye_rgb)
                arr[70:85, 58:72] = iris
                if not wink:
                    arr[65:90, 120:150] = (245, 245, 245)
                    arr[70:85, 128:142] = iris
                else:
                    arr[78:82, 120:150] = (60, 40, 30)
                return Image.fromarray(arr)

            anchor_p = tmp_dir / "anchor.png"
            f_shaded_p = tmp_dir / "s1_shaded_f0002.png"
            f0_p = tmp_dir / "s1_s0_f0002.png"
            f1_p = tmp_dir / "s1_s1_f0024.png"
            f2_p = tmp_dir / "s1_s2_f0044.png"
            make_face((45, 30, 25)).save(anchor_p)
            make_face((45, 30, 25), shade=-20).save(f_shaded_p)  # global contrast shift only
            make_face((45, 30, 25)).save(f0_p)
            make_face((30, 140, 240), wink=True).save(f1_p)  # blue iris drift + asymmetric wink
            make_face((45, 30, 25)).save(f2_p)

            cfg = ProjectConfig(
                project_id="qa-synth",
                output_dir=tmp_dir / "out",
                base_dir=tmp_dir,
                width=200,
                height=200,
                fps=24,
                characters={"host": "Host"},
                shots=[
                    ShotConfig(
                        shot_id="s1",
                        n_frames=48,
                        mode="i2v",
                        anchor_image=str(anchor_p),
                        characters=["host"],
                    )
                ],
            )
            shot_frames = [("s1", [f0_p, f1_p, f2_p])]
            fb = {"s1": [("host", (0, 0, 200, 200))]}

            # Pure global shading shift must NOT false-positive eye_color_drift or eye_asymmetry_drop
            clean_eye_res = analyze_eye_integrity(cfg, [("s1", [f_shaded_p, f2_p])], fb)
            self.assertEqual(clean_eye_res["status"], "pass")
            self.assertEqual(clean_eye_res["shots"]["s1"]["flags"], [])

            eye_res = analyze_eye_integrity(cfg, shot_frames, fb)
            self.assertEqual(eye_res["status"], "warn")
            self.assertIn("host:eye_asymmetry_drop", eye_res["shots"]["s1"]["flags"])
            self.assertIn("host:eye_color_drift", eye_res["shots"]["s1"]["flags"])

            rms = np.full(48, 0.15, dtype=np.float32)
            lip_res = analyze_lip_sync(cfg, shot_frames, fb, audio_rms=rms, ass_intervals=intervals)
            self.assertEqual(lip_res["lip_sync_mode"], "prompt_only_unaligned")
            self.assertIn("unaligned_diffusion_lipsync", lip_res["shots"]["s1"]["flags"])
            self.assertIn("host:frozen_mouth_during_speech", lip_res["shots"]["s1"]["flags"])

            # Two-shot where both hosts keep frozen mouths during speech must also flag
            fb_two = {"s1": [("host_a", (0, 0, 200, 200)), ("host_b", (0, 0, 200, 200))]}
            lip_two = analyze_lip_sync(cfg, [("s1", [f0_p, f2_p])], fb_two, audio_rms=rms, ass_intervals=intervals)
            self.assertIn("all_hosts_frozen_mouth_during_speech", lip_two["shots"]["s1"]["flags"])

            eye_sheets = build_face_eye_sheets(cfg, shot_frames, fb, tmp_dir / "sheets", audio_rms=rms, ass_intervals=intervals)
            self.assertEqual(len(eye_sheets), 1)
            self.assertTrue(eye_sheets[0].exists())

    def test_ep14_project_config_validates_schema(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "ai_ep14_hiring_bias.json"
        cfg = load_project(cfg_path)
        self.assertEqual(validate_project(cfg, check_files=False), [])
        self.assertEqual(sum(s.n_frames for s in cfg.shots), 678)

    def test_ep15_project_config_validates_schema(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "ai_ep15_search_smuggling.json"
        cfg = load_project(cfg_path)
        self.assertEqual(validate_project(cfg, check_files=False), [])
        self.assertEqual(sum(s.n_frames for s in cfg.shots), 707)

    def test_ep16_project_config_validates_schema(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "ai_ep16_firefox_146_bugs.json"
        cfg = load_project(cfg_path)
        self.assertEqual(validate_project(cfg, check_files=False), [])
        self.assertEqual(sum(s.n_frames for s in cfg.shots), 666)

    def test_cli_plan_command(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out_q = Path(tmp) / "example_q.json"
            res = subprocess.run(
                [
                    r"F:\Wan2GP\env_uv\Scripts\python.exe",
                    "-m",
                    "harness.pipeline",
                    "plan",
                    "--config",
                    str(repo_root / "configs" / "example_project.json"),
                    "--no-file-check",
                    "--out",
                    str(out_q),
                ],
                check=False,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            # anchor_image doesn't exist for example_project.json, so verify CLI fails cleanly with FileNotFoundError
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Anchor image not found", res.stderr)


if __name__ == "__main__":
    unittest.main()
