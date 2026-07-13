# MagicBot XS (15-DoF) assets + PKL motion prep

This directory holds the **MagicBot XS** (15-DoF) robot description and local
motion-prep helpers for retargeted motion-capture `.pkl` clips. It is a sibling
workspace for inspecting and selecting XS clips; the IsaacLab training task
itself lives under `legged_lab/envs/dreame/xs_run_cfg.py`.

> **Scope note:** `xs_run` is a registered IsaacLab task in the main package.
> This directory does not register tasks; it provides the XS model, PKL viewer,
> clip analyzer, window picker, and the mechanical save step that writes the
> smoothed/trimmed PKLs consumed by `prepare_xs_amp_from_pkl.py`.

## Robot

15-DoF humanoid. Root link `pelvis` (floating base) + 15 revolute joints:

```text
L/R hip_yaw, hip_roll, hip_pitch, knee_pitch, ankle_pitch (10)
waist_yaw                                                        (1)
L/R shoulder_pitch, elbow_pitch                                  (4)
```

DoF order matches the PKL `dof_pos` column order and
`config/joint_names_MagicBot_XS_202605-V02.yaml`; MuJoCo `qpos[7:]` is assigned
directly, no remap.

## Layout

```text
magicbot-XS/
  urdf/  MagicBot_XS_202605-V02.urdf  (+ .csv SolidWorks export)  -- source
  config/joint_names_MagicBot_XS_202605-V02.yaml                   -- joint order
  meshes/*.STL                                                     -- 16 visual meshes
  mjcf/
    MagicBot_XS_floating.xml   -- generated floating-base MJCF (nq=22, +ground)
    build_floating_mjcf.py     -- regenerates the MJCF from the URDF
  vis_pkl_dataset_xs.py        -- PKL clip browser (Tkinter + offscreen MuJoCo)
  analyze_xs_clips.py          -- read-only clip metrics using preview smoothing
  pick_xs_clips.py             -- read-only ranked trim-window picker
  save_picks_to_motions.py     -- writes selected smoothed + trimmed PKLs
  motions/                     -- current selected smoothed/trimmed PKLs
```

Source robot package: `MagicBot_XS_202605-V02` (ROS package, URDF + STL meshes).
The shipped URDF compiles in MuJoCo as **fixed-base** (root welded to world),
which cannot show locomotion translating across the ground, so
`mjcf/MagicBot_XS_floating.xml` is generated with a free joint on `pelvis`
(`nq = 7 + 15 = 22`) plus a visual ground plane.

## PKL clip schema

Each `.pkl` is a dict:

- `root_pos`: `(N, 3)` world-frame pelvis translation
- `root_rot`: `(N, 4)` quaternion in **xyzw**
- `dof_pos`: `(N, 15)` joint angles in XS URDF declaration order
- `fps`
- `local_body_pos`: `(N, 16, 3)`, when present
- `link_body_list`, when present

The viewer converts `root_rot` from xyzw to wxyz (`[:, [3, 0, 1, 2]]`) before
writing MuJoCo `qpos[3:7]`.

## Usage

```bash
pip install mujoco pillow numpy      # if not already present

# Replay the shared XS clip set (default folder is the pkl_xs dir):
python vis_pkl_dataset_xs.py

# Override the clip folder / model / behavior:
python vis_pkl_dataset_xs.py --pkl_folder <dir> --mjcf <path.xml>
python vis_pkl_dataset_xs.py --loop_each
```

Controls: `Space` pause/resume, `Left/Right` previous/next clip, `Up/Down` step
a frame when paused, `R` restart clip, `Home/End` first/last, `Q`/`Esc` quit.

## PKL selection, smoothing, and trimming

The local XS PKL pipeline is:

1. Preview all source clips:

   ```bash
   python vis_pkl_dataset_xs.py --pkl_folder <source-pkl-dir> --decimate 4 --smooth 24
   ```

   `--smooth` is preview-only and does not modify source PKLs. Smoothing is a
   moving average at native FPS, then decimation for viewing.

2. Compute read-only metrics for every source PKL:

   ```bash
   python analyze_xs_clips.py --pkl_folder <source-pkl-dir> --smooth 24 --target_fps 60
   ```

3. Rank candidate windows:

   ```bash
   python pick_xs_clips.py --pkl_folder <source-pkl-dir> --smooth 24 --target_fps 30 --top 8
   ```

   This only prints candidates; it does not write files.

4. Edit the `PICKS` list in `save_picks_to_motions.py`, then write the selected
   clips:

   ```bash
   python save_picks_to_motions.py --src_folder <source-pkl-dir>
   ```

   This is the step that actually smooths the whole source clip with
   `SMOOTH_WINDOW = 24`, extracts each selected time window, decimates to
   `TARGET_FPS = 60.0`, and writes `magicbot-XS/motions/*_trim_*.pkl`.

5. Convert those PKLs into AMP JSON `.txt` expert/display clips:

   ```bash
   python legged_lab/scripts/prepare_xs_amp_from_pkl.py --input_pkl magicbot-XS/motions/*.pkl --output_fps 60
   ```

Current selected PKLs in `motions/`:

- `TEST01_FULL_004_YU_trim_3500_6500.pkl`
- `TEST01_FULL_001_YU_trim_2270_5770.pkl`
- `GO_FOWARD_FULLRUN_240HZ_001_YU_trim_4000_6500.pkl`
- `SIT_RUN_CICLE_240HZ_006_YU_trim_2930_7430.pkl`
- `GO_BACK_240HZ_001_YU_trim_2000_5000.pkl`

## Regenerate the MJCF

```bash
python mjcf/build_floating_mjcf.py
```

Asserts `nq==22`, `njnt==16`, and that the 15 hinges follow the PKL dof order.
