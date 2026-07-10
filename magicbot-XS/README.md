# MagicBot XS (15-DoF) — assets + PKL motion viewer

This directory holds the **MagicBot XS** (15-DoF) robot description and a
Tkinter/MuJoCo browser to replay retargeted motion-capture `.pkl` clips. It is a
sibling of the Z1 (24-DoF) / Z2 (31-DoF) assets used by the four registered
IsaacLab training tasks.

> **Scope note:** no training task is registered for XS. This directory provides
> the robot model + a standalone visualization tool only — `legged_lab/envs/__init__.py`
> is untouched (only `walk_z1_transfer`, `walk_z1_transfer_vx6`,
> `walk_z1_omni_run`, `z2_walk` remain registered).

## Robot

15-DoF humanoid. Root link `pelvis` (floating base) + 15 revolute joints:

```
L/R hip_yaw, hip_roll, hip_pitch, knee_pitch, ankle_pitch (10)
waist_yaw                                                        (1)
L/R shoulder_pitch, elbow_pitch                                  (4)
```

DoF order matches the PKL `dof_pos` column order and
`config/joint_names_MagicBot_XS_202605-V02.yaml` — MuJoCo `qpos[7:]` is assigned
directly, no remap.

## Layout

```
magicbot-XS/
  urdf/  MagicBot_XS_202605-V02.urdf  (+ .csv SolidWorks export)  -- source
  config/joint_names_MagicBot_XS_202605-V02.yaml                   -- joint order
  meshes/*.STL                                                     -- 16 visual meshes
  mjcf/
    MagicBot_XS_floating.xml   -- generated floating-base MJCF (nq=22, +ground)
    build_floating_mjcf.py     -- regenerates the MJCF from the URDF
  vis_pkl_dataset_xs.py        -- PKL clip browser (Tkinter + offscreen MuJoCo)
```

Source robot package: `MagicBot_XS_202605-V02` (ROS package, URDF + STL meshes).
The shipped URDF compiles in MuJoCo as **fixed-base** (root welded to world),
which cannot show locomotion translating across the ground, so
`mjcf/MagicBot_XS_floating.xml` is generated with a free joint on `pelvis`
(`nq = 7 + 15 = 22`) plus a visual ground plane.

## PKL clip schema (read directly by the viewer)

Each `.pkl` is a dict: `root_pos (N,3)`, `root_rot (N,4)` **xyzw**, `dof_pos (N,15)`,
`fps`, `local_body_pos (N,16,3)`, `link_body_list`. The viewer converts
`root_rot` xyzw→wxyz (`[:, [3, 0, 1, 2]]`) before writing MuJoCo `qpos[3:7]`.

## Usage

```bash
pip install mujoco pillow numpy      # if not already present

# Replay the shared XS clip set (default folder is the pkl_xs dir):
python vis_pkl_dataset_xs.py

# Override the clip folder / model / behavior:
python vis_pkl_dataset_xs.py --pkl_folder <dir> --mjcf <path.xml>
python vis_pkl_dataset_xs.py --loop_each            # loop each clip instead of auto-advancing
```

Controls: `Space` pause/resume · `Left/Right` prev/next clip · `Up/Down` step a
frame (when paused) · `R` restart clip · `Home/End` first/last · `Q`/`Esc` quit.

## Regenerate the MJCF

```bash
python mjcf/build_floating_mjcf.py
```

Asserts `nq==22`, `njnt==16`, and that the 15 hinges follow the PKL dof order.
