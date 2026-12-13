# Consistency Guidelines for Local 3D-to-Smooth Video Production

Use these guidelines whenever creating a new project config (`configs/<project>.json`) so characters, framing, text, and pacing stay consistent across shots and episodes.

---

## 1. Character & Identity Lock
- **Always use Image-to-Video (`image_prompt_type: "S"`) for recurring characters**: Pure Text-to-Video drifts hair, face shape, and wardrobe between shots. Anchor every character shot to a clean 3D keyframe (`anchor_image`).
- **Write a short, reusable `characters` bible in `project.json`**:
  - Explicitly lock **hair color + style** (e.g., `"jet-black bob haircut"`), **eye color** (e.g., `"dark brown eyes unchanged"`), **eyewear** (e.g., `"no glasses"` vs. `"rectangular amber glasses"`), and **wardrobe**.
  - Never leave eye color or hair vague (e.g., `"dark eyes"` can drift green in close-ups; specify `"dark brown eyes"`).
- **Zero held props during diffusion**: Keep hands empty (`"bare hands only, zero held props"`) so fingers don't warp around pens, mugs, or phones.

---

## 2. Motion & Prompt Discipline
- **Describe subtle, human-scale motion only**: Prefer `"natural blinking, subtle head tilt, gentle hand gestures while speaking, smooth breathing"` over dramatic camera swings or rapid full-body turns.
- **Lock camera framing per shot**: Match the anchor frame's framing (`"static medium two-shot with gentle broadcast push-in"`), never asking the model to cut or jump to a new angle mid-shot.
- **Use deterministic seeds**: Assign an explicit `seed` per shot in `project.json` so a single flawed shot can be surgically re-rolled (`--shots shot_05 --seed-offset 20`) without touching good shots.

---

## 3. Text, Monitors & Motion Graphics (Zero-Diffusion Rule)
- **Never trust 480p diffusion for small text**: Any readable card, chart, UI monitor, stat pill, or logo must be composited at full target resolution (`1080×1920` or `1920×1080`) in **Track B (Compositor)** using either:
  - **Canonical override** (`mode: "canonical"`) for full-frame title/hook cards.
  - **Feathered region overlay** (`overlays: [{x0, y0, x1, y1, feather}]`) for in-scene monitors or desk plaques.
- **Safe clearance margin**: Keep feathered overlay boxes at least **10–14 px clear** of character hair/heads (e.g., monitor bottom `y1 <= 634` when heads start at `y >= 648`) so edges blend invisibly.
- **Keep clean & final exports**: Always output both `_clean.mp4` (no captions/effects, ready for manual polish in an NLE) and `_final.mp4` (audio + captions burned in).

---

## 4. Frame Timing & Wan 2.2 Math
- **Wan 2.2 `4k + 1` rule**: Every shot's `wan_video_length` must satisfy `(wan_video_length - 1) % 4 == 0` (e.g., `49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 97`) and be **≥** the shot's exact `n_frames`.
- **Exact frame assertions**: The compositor trims every smoothed clip to exact `n_frames` and verifies via `ffprobe` before concatenation—never skip frame-count validation or audio/captions will drift.

---

## 5. Hardware & Memory Safety (6 GB VRAM / Multitasking RAM)
- **Keep all weights & caches on `F:\Wan2GP`**: Never let Hugging Face, Torch, Triton, or Gradio temp files spill onto `C:` or `D:`.
- **Use Profile 4 + 30% pinned RAM cap by default** (`--profile 4 --perc-reserved-mem-max 0.30`). Drop to `--profile 5 --perc-reserved-mem-max 0.20` whenever free system RAM falls below 10–12 GB.
- **Run `--offline` once weights are cached** so batch runs never stall on network checks.

---

## 6. Adversarial QA Loop: Eye-Integrity & Lip-Sync Checks
Run `python -m harness.qa --config <project.json> --video <final.mp4> --out-dir <qa_dir> --samples 6` after every render and inspect **both** the full-frame sheets (`qa_sheet_XX.png`) **and** the zoomed face/eye/mouth sheets (`qa_sheet_eyes_XX.png`) plus `qa_report.json`:

### 6.1 Eye-Integrity Audit (Mandatory Every Round)
Never rely solely on 360px full-frame thumbnails to judge eyes—always inspect the zoomed `qa_sheet_eyes_XX.png` strips against the left-hand `ANCHOR` tile:
- **Iris shape & symmetry**: Both eyes must stay round, open (except synchronized natural blinks), and aligned toward camera. Reject shots with asymmetric squinting, collapsed/winking eyelids, cross-eyed/wall-eyed drift, or warped pupils behind glasses (`eye_asymmetry_drop`).
- **Eye distortion & smear**: Reject melted, bulging/pop-eyed, or smeared eye regions (`eye_blur_or_smear`).
- **Eye color drift**: Irises must match the character bible (e.g., `"dark brown eyes unchanged"`). Reject any drift to blue, green, or amber (`eye_color_drift`).
- **Prompt & negative-prompt guardrails**: Include `"distorted eyes, asymmetric eyes, cross-eyed, wall-eyed, bulging eyes, misaligned pupils, deformed irises, winking, squinting, eye color change, blue eyes, green eyes"` in the project `negative_prompt`, and specify explicit eye alignment + eyewear persistence on glasses shots.

### 6.2 Lip-Sync & Speaking-Cue Audit (Mandatory Every Round)
Inspect `qa_report.json -> lip_sync` and the green `SPEAK` / amber `SILENT` badges stamped onto every `qa_sheet_eyes_XX.png` tile:
- **Audio-to-mouth alignment**: Check whether the shot's mouth motion tracks active voiceover segments (from `master_wav` RMS energy and `.ass` caption timestamps).
- **Speaking vs. silent host cues**:
  - **Speaking host** must show natural open-close mouth movement during `SPEAK` segments—flag and re-roll shots with a completely frozen/closed mouth throughout speech (`frozen_mouth_during_speech`).
  - **Listening / silent host** in two-shots must keep their mouth gently closed while the co-host speaks—explicitly state `"listens with mouth gently closed"` in `motion_prompt` and reject ghost talking during silence (`mouth_moving_during_silence`).
- **Explicit unaligned-mode reporting**: When rendering with prompt-only diffusion (`ti2v_2_2_fastwan`), `harness/qa.py` marks `lip_sync_mode: "prompt_only_unaligned"` and flags `unaligned_diffusion_lipsync` so reviewers never mistake prompt-driven mouth motion for true phoneme-locked lip-sync.

---

## 7. Audio-Driven Lip-Sync Investigation (6 GB VRAM + ~80 GB Free on `F:`)
Prompt-only Wan 2.2 TI2V 5B (`ti2v_2_2_fastwan`) animates plausible mouth motion from text prompts but **does not read the voiceover waveform**, so lips cannot be phoneme-locked out of the box.

### Current Local Cache State (`F:\Wan2GP\ckpts`, ~81.9 GB free on `F:`)
- **Cached today**: `wan2.2_text2video_5B_quanto_mbf16_int8.safetensors` (~5.0 GB), `Wan2.2_VAE.safetensors` (~2.7 GB), `umt5-xxl`, and `Florence2`.
- **Not cached**: Zero audio-driven talking-head checkpoints or `wav2vec2` audio encoders are cached locally, and batch production runs with `offline: true`.

### Evaluated Options for True Phoneme-Locked Lip-Sync
1. **WanGP `i2v_2_2_multitalk` (`Wan2.2 Multitalk 14B`, hidden/experimental `visible: false`)**:
   - *Gap*: Requires downloading the **14B** Wan 2.2 dual-noise I2V weights + `multitalk` adapter + `wav2vec2` (~20–30 GB even in int8). On 6 GB VRAM with Profile 4/5 CPU offloading, a 14B model is ~5–10× slower per shot than 5B `ti2v_2_2_fastwan`.
2. **WanGP `infinitetalk` / `infinitetalk_multi` (14B 480p) or `longcat_avatar_v1_6` (13.6B Distilled)**:
   - *Feasibility*: Fits on `F:` (~15–20 GB in int8), supports single- and two-speaker audio-driven lip-sync natively inside WanGP (`audio_guide` / `audio_guide2`), and is the cleanest in-WanGP upgrade path once downloaded. Still slower than 5B due to 14B CPU offloading on 6 GB VRAM.
3. **Lightweight Post-Pass Lip-Sync (Recommended Next Upgrade for 6 GB VRAM)**:
   - Run **MuseTalk 1.5** (~2 GB) or **LatentSync 1.6** (~3 GB) as a dedicated Track C post-pass *after* `ti2v_2_2_fastwan` 5B renders each speaking shot. Preserves 5B rendering speed and full-body/hand gestures while locking mouth pixels directly to `master_wav` per-shot audio slices within 6 GB VRAM.
   - *Status*: Not installed yet; tracked as a future harness Track C stage. Until integrated, enforce Section 6.2 speaking-vs-silent mouth-cue QA on every episode.

---

## 6. Mandatory Adversarial QA Checklist (`harness/qa.py`)
Run `python -m harness.qa --config <project.json> --video <final.mp4> --out-dir <qa_dir>` after every full render and inspect **both** the full-frame contact sheets and the magnified `*_face_*.png` eye/lip crop sheets before shipping:
1. **Eye Integrity**: Check every sampled frame at 1:1 zoom for iris/pupil distortion, cross-eyed drift, eye-color shift, double-eyelid artifacts, or glasses morphing. Re-roll any affected shot with `--shots <shot_id> --seed-offset 20` and explicit `"symmetrical dark brown eyes, zero eye distortion"` prompts.
2. **Lip-Sync Alignment**: Compare mouth articulation against `audio_speech_activity` in the QA report—speaking shots should show natural mouth movement during active speech and closed lips during silent pauses (and silent co-hosts must keep mouths closed). Note: 3-step `ti2v_2_2_fastwan` is prompt-driven rather than phoneme-locked; when exact phoneme lip-sync is required on close-ups, switch those shots to an audio-driven model such as WanGP's `i2v_2_2_multitalk`.
3. **Camera & Framing Stability**: Reject runaway zoom-ins, clipped hands/desk edges, or late-clip temporal ghosting.
4. **Overlay & Plaque Seams**: Inspect 1:1 crops of feathered monitors and desk plaques to confirm zero double-edge seams or hair clipping.
5. **Exact Frame Count**: Confirm `frame_count_match: true` (`actual_frames == expected_frames`) in the QA report.
