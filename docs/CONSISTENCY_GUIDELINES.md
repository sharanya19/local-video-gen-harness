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
