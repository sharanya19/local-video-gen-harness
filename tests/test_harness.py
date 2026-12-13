"""Unit and FFmpeg integration tests for the generic video smoothing & overlay harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from harness.compositor import (
    compose_project,
    find_rendered_shot,
    probe_frame_count,
    run_ffmpeg,
)
from harness.graphics_cpu import prepare_graphics_assets, write_feathered_mask
from harness.ingest import ingest_raw_video
from harness.schema import (
    OVERLAY_PRESETS,
    PROMPT_PRESETS,
    OverlayRegion,
    ProjectConfig,
    ShotConfig,
    load_project,
    next_wan_frame_count,
    resolve_overlay_preset,
    validate_project,
)
from harness.smooth_gpu import (
    compose_negative_prompt,
    compose_prompt,
    write_wangp_queue,
)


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

    def test_prompt_and_overlay_presets_and_dedup(self) -> None:
        x0, y0, x1, y1, feather = resolve_overlay_preset("upper_monitor", 1080, 1920)
        self.assertTrue(0 <= x0 < x1 <= 1080)
        self.assertTrue(0 <= y0 < y1 <= 1920)
        self.assertLessEqual(y1, 640)  # Clears character hairlines
        self.assertGreater(feather, 0)
        self.assertIn("lower_plaque", OVERLAY_PRESETS)
        with self.assertRaises(ValueError):
            resolve_overlay_preset("nonexistent_preset", 1080, 1920)

        cfg = ProjectConfig(
            project_id="preset-test",
            output_dir=Path("outputs/preset-test"),
            style_bible="Clean 3D studio.",
            negative_prompt="blurry, zoom in, BLUE EYES",
            default_prompt_presets=["locked_framing", "eye_integrity"],
            characters={"a": "Host A."},
            shots=[
                ShotConfig(
                    shot_id="s1",
                    n_frames=48,
                    mode="t2v",
                    characters=["a"],
                    motion_prompt="Speaks calmly.",
                    prompt_presets=["eye_integrity", "active_speaker"],
                    extra_negative_prompt="frozen mouth, extra glare",
                )
            ],
        )
        self.assertEqual(validate_project(cfg, check_files=False), [])
        pos = compose_prompt(cfg, cfg.shots[0])
        self.assertIn(PROMPT_PRESETS["locked_framing"]["positive"], pos)
        self.assertIn(PROMPT_PRESETS["eye_integrity"]["positive"], pos)
        self.assertIn(PROMPT_PRESETS["active_speaker"]["positive"], pos)
        # Duplicate preset across default + shot must only appear once
        self.assertEqual(pos.count(PROMPT_PRESETS["eye_integrity"]["positive"]), 1)

        neg = compose_negative_prompt(cfg, cfg.shots[0])
        tokens = [t.strip().lower() for t in neg.split(",")]
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertIn("extra glare", tokens)
        self.assertIn("zoom in", tokens)

    def test_wangp_root_derivation_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_file = tmp_dir / "proj.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "project_id": "env-test",
                        "wangp": {"root": str(tmp_dir / "custom_wgp")},
                        "audio": None,
                        "characters": None,
                        "shots": [{"shot_id": "s1", "n_frames": 48, "mode": "t2v"}],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("WANGP_PYTHON", None)
                os.environ.pop("WANGP_CACHE_ROOT", None)
                cfg = load_project(cfg_file)
            self.assertEqual(cfg.wangp.root, tmp_dir / "custom_wgp")
            self.assertEqual(cfg.wangp.cache_root, tmp_dir / "custom_wgp" / ".cache")
            self.assertEqual(cfg.wangp.python_exe.parents[2], tmp_dir / "custom_wgp")

    def test_adversarial_schema_and_compositor_edge_cases(self) -> None:
        # Unsafe IDs, duplicate overlay names, missing frame_sequence start_frame, bad resolution
        cfg = ProjectConfig(
            project_id="../escape",
            output_dir=Path("outputs/bad"),
            shots=[
                ShotConfig(
                    shot_id="bad/shot",
                    n_frames=48,
                    mode="t2v",
                    prompt_presets=["nope"],
                    overlays=[
                        OverlayRegion("dup", "frame_sequence", "f_%04d.png", 10, 10, 100, 100),
                        OverlayRegion("dup", "image", "a.png", 10, 10, 100, 100),
                    ],
                )
            ],
        )
        cfg.wangp.resolution = "badres"
        cfg.wangp.num_inference_steps = 0
        errors = "\n".join(validate_project(cfg, check_files=False))
        self.assertIn("unsafe path characters", errors)
        self.assertIn("duplicate overlay name", errors)
        self.assertIn("start_frame >= 0", errors)
        self.assertIn("WxH", errors)
        self.assertIn("num_inference_steps", errors)
        self.assertIn("unknown prompt preset", errors)

            # find_rendered_shot must NOT confuse shot_1 with shot_10, shot_1_b, or intro_shot_1
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            (sdir / "2026_seed1010_shot_10.mp4").write_bytes(b"")
            (sdir / "shot_1_b.mp4").write_bytes(b"")
            (sdir / "intro_shot_1.mp4").write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                find_rendered_shot(sdir, "shot_1")
            prefixed = sdir / "2026_seed1001_shot_1.mp4"
            prefixed.write_bytes(b"")
            self.assertEqual(find_rendered_shot(sdir, "shot_1"), prefixed)
            exact = sdir / "shot_1(2).mp4"
            exact.write_bytes(b"")
            self.assertEqual(find_rendered_shot(sdir, "shot_1"), exact)

        # load_project must handle null optional fields and empty WANGP_ROOT cleanly
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            null_cfg = tmp_dir / "nulls.json"
            null_cfg.write_text(
                json.dumps(
                    {
                        "project_id": "null-ok",
                        "style_bible": None,
                        "negative_prompt": None,
                        "shots": [
                            {
                                "shot_id": "s1",
                                "n_frames": 48,
                                "mode": "t2v",
                                "motion_prompt": None,
                                "overlays": [
                                    {
                                        "name": "mon",
                                        "preset": "upper_monitor",
                                        "x0": None,
                                        "feather": None,
                                        "source_type": "image",
                                        "source_path": "a.png",
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"WANGP_ROOT": ""}, clear=False):
                loaded = load_project(null_cfg)
            self.assertEqual(loaded.style_bible, "")
            self.assertEqual(loaded.negative_prompt, ProjectConfig.negative_prompt)
            self.assertEqual(loaded.shots[0].motion_prompt, "")
            self.assertEqual(loaded.wangp.root, Path(r"F:\Wan2GP"))
            self.assertEqual(validate_project(loaded, check_files=False), [])

        with self.assertRaises(ValueError):
            resolve_overlay_preset("upper_monitor", 0, 1920)
        with self.assertRaises(ValueError):
            ingest_raw_video(Path("unused.mp4"), "../bad", Path("unused_out"))

        # write_wangp_queue must reject unknown shot_filter IDs
        with tempfile.TemporaryDirectory() as tmp:
            cfg2 = ProjectConfig(
                project_id="ok",
                output_dir=Path(tmp),
                shots=[ShotConfig(shot_id="s1", n_frames=48, mode="t2v")],
            )
            with self.assertRaises(ValueError):
                write_wangp_queue(cfg2, Path(tmp) / "q.json", shot_filter={"typo_shot"})

    def test_qa_anchor_blink_camera_drift_and_overlay_seams(self) -> None:
        from harness.qa import (
            analyze_anchor_blink,
            analyze_camera_drift,
            analyze_overlay_seams,
            analyze_shot_audio_activity,
            audit_project_anchors,
            build_contact_sheets,
            build_face_crop_sheets,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1) Open-eye vs closed-eye (mid-blink) anchor detection
            open_arr = np.full((200, 200, 3), (215, 175, 150), dtype=np.uint8)
            open_arr[65:90, 50:82] = (248, 248, 248)
            open_arr[70:85, 58:74] = (35, 25, 20)
            open_arr[65:90, 118:150] = (248, 248, 248)
            open_arr[70:85, 126:142] = (35, 25, 20)

            blink_arr = np.full((200, 200, 3), (215, 175, 150), dtype=np.uint8)
            blink_arr[77:80, 50:82] = (120, 90, 75)
            blink_arr[77:80, 118:150] = (120, 90, 75)

            open_res = analyze_anchor_blink(open_arr, face_boxes=[(0, 0, 200, 200)])
            blink_res = analyze_anchor_blink(blink_arr, face_boxes=[(0, 0, 200, 200)])
            self.assertFalse(open_res["likely_blink"])
            self.assertTrue(blink_res["likely_blink"])
            self.assertGreater(open_res["min_openness_score"], blink_res["min_openness_score"])

            blink_p = tmp_dir / "blink_anchor.png"
            Image.fromarray(blink_arr).save(blink_p)

            # 2) Runaway camera zoom-in detector (1.35x center zoom vs static)
            rng = np.random.default_rng(7)
            base_scene = np.zeros((240, 180, 3), dtype=np.uint8)
            for y in range(0, 240, 20):
                for x in range(0, 180, 20):
                    color = rng.integers(30, 230, size=3, dtype=np.uint8)
                    base_scene[y : y + 20, x : x + 20] = color
            base_im = Image.fromarray(base_scene)
            cw, ch = round(180 / 1.35), round(240 / 1.35)
            x0, y0 = (180 - cw) // 2, (240 - ch) // 2
            zoomed_im = base_im.crop((x0, y0, x0 + cw, y0 + ch)).resize(
                (180, 240), Image.Resampling.BILINEAR
            )

            f_static_0 = tmp_dir / "s_static_s0_f0000.png"
            f_static_1 = tmp_dir / "s_static_s1_f0040.png"
            f_zoom_0 = tmp_dir / "s_zoom_s0_f0048.png"
            f_zoom_1 = tmp_dir / "s_zoom_s1_f0090.png"
            base_im.save(f_static_0)
            base_im.save(f_static_1)
            base_im.save(f_zoom_0)
            zoomed_im.save(f_zoom_1)

            # 3) Hard overlay seam vs smoothly feathered overlay
            seam_arr = np.full((240, 180, 3), 120, dtype=np.uint8)
            seam_arr[40:120, 30:150] = 240  # Hard unfeathered jump right at overlay box
            f_seam = tmp_dir / "s_seam_s0_f0096.png"
            Image.fromarray(seam_arr).save(f_seam)

            smooth_ov = OverlayRegion("mon", "image", "unused.png", 30, 40, 150, 120, feather=10)
            smooth_mask_p = tmp_dir / "smooth_mask.png"
            write_feathered_mask(smooth_mask_p, 180, 240, smooth_ov)
            alpha = np.array(Image.open(smooth_mask_p), dtype=np.float32)[..., None] / 255.0
            smooth_comp = np.round(
                np.full((240, 180, 3), 240, dtype=np.float32) * alpha
                + np.full((240, 180, 3), 40, dtype=np.float32) * (1.0 - alpha)
            ).astype(np.uint8)
            f_smooth = tmp_dir / "s_smooth_s0_f0096.png"
            Image.fromarray(smooth_comp).save(f_smooth)

            # Static high-contrast monitor overlay on a 1.35x zooming background must still flag zoom
            mon_patch = np.zeros((70, 150, 3), dtype=np.uint8)
            mon_patch[::4, :] = 250
            z0_ov = np.array(base_im)
            z0_ov[10:80, 15:165] = mon_patch
            z1_ov = np.array(zoomed_im)
            z1_ov[10:80, 15:165] = mon_patch
            f_zoom_ov_0 = tmp_dir / "s_zoom_ov_s0_f0000.png"
            f_zoom_ov_1 = tmp_dir / "s_zoom_ov_s1_f0040.png"
            Image.fromarray(z0_ov).save(f_zoom_ov_0)
            Image.fromarray(z1_ov).save(f_zoom_ov_1)

            cfg = ProjectConfig(
                project_id="qa-extra",
                output_dir=tmp_dir / "out",
                base_dir=tmp_dir,
                width=180,
                height=240,
                fps=24,
                shots=[
                    ShotConfig(shot_id="s_static", n_frames=48, mode="i2v", anchor_image=str(blink_p)),
                    ShotConfig(shot_id="s_zoom", n_frames=48, mode="t2v"),
                    ShotConfig(
                        shot_id="s_zoom_ov",
                        n_frames=48,
                        mode="t2v",
                        overlays=[OverlayRegion("mon", "image", "unused.png", 15, 10, 165, 80, feather=6)],
                    ),
                    ShotConfig(
                        shot_id="s_seam",
                        n_frames=48,
                        mode="t2v",
                        overlays=[OverlayRegion("mon", "image", "unused.png", 30, 40, 150, 120, feather=8)],
                    ),
                    ShotConfig(
                        shot_id="s_smooth",
                        n_frames=48,
                        mode="t2v",
                        overlays=[smooth_ov],
                    ),
                ],
            )
            anchor_audit = audit_project_anchors(cfg)
            self.assertEqual(anchor_audit["status"], "warn")
            self.assertIn("s_static", anchor_audit["flagged_shots"])

            drift_res = analyze_camera_drift(
                cfg,
                [
                    ("s_static", [f_static_0, f_static_1]),
                    ("s_zoom", [f_zoom_0, f_zoom_1]),
                    ("s_zoom_ov", [f_zoom_ov_0, f_zoom_ov_1]),
                ],
            )
            self.assertEqual(drift_res["shots"]["s_static"]["status"], "pass")
            self.assertEqual(drift_res["shots"]["s_zoom"]["status"], "warn")
            self.assertIn("runaway_camera_zoom", drift_res["shots"]["s_zoom"]["flags"])
            self.assertEqual(drift_res["shots"]["s_zoom_ov"]["status"], "warn")
            self.assertIn("runaway_camera_zoom", drift_res["shots"]["s_zoom_ov"]["flags"])

            seam_res = analyze_overlay_seams(cfg, [("s_seam", [f_seam]), ("s_smooth", [f_smooth])])
            self.assertEqual(seam_res["shots"]["s_seam"]["status"], "warn")
            self.assertIn("mon:overlay_seam_artifact", seam_res["shots"]["s_seam"]["flags"])
            self.assertEqual(seam_res["shots"]["s_smooth"]["status"], "pass")

            # 4) Edge cases: empty shot paths, invalid crop_box, short WAV segment
            self.assertEqual(build_contact_sheets([("empty", [])], tmp_dir / "c_empty"), [])
            self.assertEqual(build_face_crop_sheets([("empty", [])], tmp_dir / "f_empty"), [])
            with self.assertRaises(ValueError):
                build_face_crop_sheets([], tmp_dir / "f_bad", crop_box=(0.8, 0.2, 0.2, 0.8))

            short_wav = tmp_dir / "tiny.wav"
            with wave.open(str(short_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes((np.ones(100, dtype=np.int16) * 10000).tobytes())
            act = analyze_shot_audio_activity(cfg, short_wav)
            self.assertEqual(len(act), 5)
            self.assertEqual(act[0]["active_speech_ratio"], 1.0)

    def test_compose_project_burns_tricky_ass_caption_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            raw_mp4 = t / "s1.mp4"
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=1.0:size=160x160:rate=24",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(raw_mp4),
                ]
            )
            cap_dir = t / "caps"
            cap_dir.mkdir()
            cap_file = cap_dir / "my captions [v1] 'test'.ass"
            cap_file.write_text(
                "[Script Info]\nScriptType: v4.00+\nPlayResX: 160\nPlayResY: 160\n"
                "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
                "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
                "Style: Default,Arial,16,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
                "0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Hello\n",
                encoding="utf-8",
            )
            cfg = ProjectConfig(
                project_id="cap-test",
                output_dir=t / "out",
                base_dir=t,
                width=160,
                height=160,
                fps=24,
                shots=[ShotConfig(shot_id="s1", n_frames=24, mode="t2v")],
            )
            cfg.audio.captions_file = str(cap_file)
            outputs = compose_project(cfg, shots_dir=t, work_dir=t / "out", mask_map={})
            self.assertTrue(outputs["final"].exists())
            self.assertEqual(probe_frame_count(outputs["final"]), 24)

    def test_cli_plan_command(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out_q = Path(tmp) / "example_q.json"
            res = subprocess.run(
                [
                    sys.executable,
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
