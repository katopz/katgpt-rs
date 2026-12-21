---
name: pixel-it
description: Turn a 3D model (glTF or GLB, skinned and animated, or a Seal monster id) into pixel art with riir-retro's pixel-it tool - a turntable, every action as layered sprite strips plus 8-direction sheets and GIFs, and a fireball death that heats up, shatters with short fake physics, burns under R-HRC fire light and rests burnt. Use when the owner says pixel-it, pixel this, 3d to pixel, sprite-stack a model, or names a Seal monster or NPC to pixelize.
---

# pixel-it — 3D → layered sprite → pixel art

Tool: `riir-retro/crates/pixelit` (bin `pixel-it`). Issue 011, bench 008. Pipeline:
GLB → rig (LBS skinning, every clip sampled at 12 fps) → ONE voxel grid fitted
over the union of every clip's poses (fixed scale + floor across all frames) →
surface voxelizer + interior fill → median-cut palette → `spritestack::faithful`
renders with a ground shadow → files. The death uses `spritestack::shatter` +
`rhrc` (every death frame R-HRC lit).

## ⛔ Art law (read first)

Third-party models (Seal monsters, anything licensed) and their renders are
NEVER committed — not to riir-retro, not anywhere. Output goes to the
gitignored `riir-retro/pixelit-out/<name>/`. riir-retro's committed gates use
synthetic models only. Show the owner the captures; do not commit them.

## 1. Resolve the model

A path → use it. A Seal monster id → three reads of seal-game-editor's
`content/working.db` (read-only):

```sh
cd ~/git/seal-game-editor
sqlite3 -readonly content/working.db "
  select mm.model_num, mm.model_name, k.rel_path
  from monster m
  join monster_model mm on mm.model_num = m.model_ref
  join asset_key k on k.asset_id = mm.file
  where m.monster_id = 5362;"
# -> 922|T_taran_empera|models/actor/monster/monster_taran_empera.glb
# file = content/assets/<rel_path>
```

NPCs/players: same idea through their model tables + `asset_key`; or browse
`content/assets/models/actor/`. Peek at a GLB's clips first if you want:
`python3 -c "import json,struct,sys;b=open(sys.argv[1],'rb').read();j=json.loads(b[20:20+struct.unpack('<I',b[12:16])[0]]);print([a.get('name') for a in j.get('animations',[])])" model.glb`

## 2. Run (m3 is fine: ~13 s, 1.2 GB RSS for a 1.6k-vertex, 10-clip model)

```sh
cd ~/git/riir-retro
CARGO_TARGET_DIR=/tmp/riir-retro cargo run -q --release -p pixelit -- \
  ../seal-game-editor/content/assets/models/actor/monster/monster_taran_empera.glb \
  --out pixelit-out/spider-5362
```

Flags (defaults): `--res 64` voxels on the longest axis (32 = chunkier, 96 =
finer) · `--size 128` px canvas, power of two (the death canvas is 2× it, the
R-HRC grid) · `--dirs 8` · `--palette 24` colours · `--scale 3` GIF upscale ·
`--elev 34` camera elevation · `--no-death`.

## 3. Outputs (`pixelit-out/<name>/`)

| file | what |
|---|---|
| `turntable.gif` | idle frame 0, 36 yaw steps of 10° |
| `<clip>_layers.png` | layered sprite strips, one row per frame; slice z at columns z·w..(z+1)·w (the `faithful::read_stack` layout — loads straight back into a sprite stack) |
| `<clip>_sheet.png` | rows = 8 directions (yaw −56° + k·45°), cols = frames, transparent with a semi-transparent shadow |
| `<clip>.gif` | default 3/4 direction, 12 fps |
| `death_fireball.gif` / `_sheet.png` / `_layers.png` | 24 fps: fireball → heat over the death clip → shatter → fire + light → charred hold; layers = the heated death-clip volumes |
| `overview.png` | frame 0 of every clip + two death frames |
| `manifest.txt` | grid, palette, camera, frame counts, elapsed |

## 4. Look before you report

Read `overview.png`, then crop a few death frames into one contact sheet (PIL):

```sh
cd pixelit-out/<name> && python3 -c "
from PIL import Image
im=Image.open('death_fireball_sheet.png'); w=im.height//8; n=im.width//w
picks=[int(i*(n-1)/9) for i in range(10)]
out=Image.new('RGBA',(w*5,w*2))
for i,f in enumerate(picks): out.paste(im.crop((f*w,0,(f+1)*w,w)),((i%5)*w,(i//5)*w))
out.save('/tmp/pixelit_death.png')"
```

Then Read `/tmp/pixelit_death.png` (and crop + 2× upscale a frame to judge the fire). Give a verdict on how it looks. Do not just
say the files exist.

## 5. Tuning (code, riir-retro)

- Death timing, piece count, exposure, ambient: `crates/pixelit/src/fx.rs`
  `DeathSpec::default()` (fireball 0.6 s, burst 1.8 s, hold 0.9 s, 24 pieces,
  stops 1.5, ambient 0.62). Light look: `GROUND`, `BODY_OPACITY` (0.55 — at
  1.0 a 2D silhouette throws hard shadows the length of the canvas), the
  hot-voxel emission factor in `light()`.
- Fire look: `crates/pixelit/src/fire.rs` (pixelfx-distilled, MIT notice in
  `crates/pixelit/NOTICE-pixelfx.md`): `FIRE`/`SMOKE` ramps, puff/smoke/spark/
  ember/brand drawing, `tongue`/`blade`. Tongue size/spacing and burst counts:
  `fx.rs` (`spots(.., 9, ..)`, `burst()`). Fire cost: `cargo run --release -p
  pixelit --example fire_bench` (~0.28 ms/frame at 1.6k particles, bench 009).
  More effects to distill live in pixelfx (`git clone` into riir-retro `.raw/`).
- Scatter distance / bounce / spin: `spritestack::shatter::Blast::short` (reach
  0.45 × longest axis, so pieces never fly far).
- Heat and char ramps: `spritestack::shatter::{heat, char_colour}`.
- Clip pick for the death: name contains `death`/`die`/`dead`; idle:
  `idle`/`stand` (`fx::find_clip`). No death clip → the rest pose heats for 0.8 s.
- Gates after a change: `CARGO_TARGET_DIR=/tmp/riir-retro cargo test -p pixelit -p spritestack --release`
  + workspace clippy `-D warnings`.

## Limits (known)

- Textures: base colour only, nearest texel, alpha < 128 = hole; no vertex
  colours or emissive maps. Morph targets are ignored.
- Lighting is a 2D screen-space fake (R-HRC over the canvas): the body is a
  dense medium, the ground is not an occluder.
- The palette comes from the idle frame; a clip with new colours (a cast glow)
  is snapped to it.
