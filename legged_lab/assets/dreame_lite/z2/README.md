# magicbot-z2_description

URDF / MJCF robot description package for the **MagicLab Magicbot Z2** humanoid
(31 actuated revolute joints + a 6-DoF floating base). Contains the link/inertial
definitions, visual meshes, collision primitives, joint limits, and actuator specs
needed to simulate the robot in either IsaacLab/Omniverse or plain MuJoCo.

> This repository is a mirror of the official MagicLab package
> (`gitlab.magiclab.top/a2409-magiclitehumanoid/magicbot-z2_description`),
> reorganized for the `humanoid-terrain-dynamics` AMP locomotion work and
> supplemented with the documentation below.

---

## Robot overview

| | |
|---|---|
| Robot | MagicLab Magicbot Z2 |
| Actuated DoF | **31** revolute joints |
| Floating base | 6-DoF free joint (in `*_hosted.xml` only — see below) |
| Links | 32 (pelvis + 31 actuated links) |

Joint breakdown (depth-first order, matches `qpos` / actuator order in the MJCF):

| Group | Joints | Count |
|---|---|---:|
| Legs | hip_pitch · hip_roll · hip_yaw · knee · ankle_pitch · ankle_roll (×2) | 12 |
| Waist | waist_yaw · waist_roll · waist_pitch | 3 |
| Head | head_pitch · head_yaw | 2 |
| Arms | shoulder_pitch · shoulder_roll · shoulder_yaw · elbow · wrist_roll · wrist_pitch · wrist_yaw (×2) | 14 |
| **Total** | | **31** |

---

## Package layout

```
magicbot-z2_description/
├── urdf/
│   └── MagicBotZ2.urdf          # robot definition for IsaacLab / Omniverse
├── mjcf/
│   ├── MagicBotZ2.xml           # bare robot kinematic tree (fragment, no world)
│   └── MagicBotZ2_hosted.xml    # self-contained runnable MuJoCo scene
├── meshes/
│   └── *.STL                    # 35 visual meshes (referenced by urdf + mjcf)
└── README.md
```

> **Mesh note.** `meshes/` ships 35 STLs. The URDF and MJCF reference 32 of them
> (one per link). The extras — `pelvis_link.STL` and the `*_ankle_roll_C_link.STL`
> files — are alternate/collision mesh variants retained from the upstream package
> but not currently referenced by either model file.

---

## URDF vs MJCF — which one do I use?

| | `urdf/MagicBotZ2.urdf` | `mjcf/*.xml` |
|---|---|---|
| Format | URDF (flat `<link>`/`<joint>`) | MuJoCo MJCF (nested `<body>`) |
| Used by | **IsaacLab / Omniverse** training | **plain MuJoCo** (sim2sim, policy playback) |
| Joint limits | angle `range` **+** `effort` / `velocity` | angle `range` only; torque set in `<actuator>` |
| Collision geometry | **none** (visual meshes only) | capsule / sphere primitives (`group=3`, `*_collision`) |
| Floating base | none — added at runtime by IsaacLab | `<freejoint>` (in `*_hosted.xml`) |

**Rule of thumb:** load the **URDF** in IsaacLab (it constructs the articulation,
floating base, and contact physics itself); load the **MJCF** in MuJoCo (the URDF
has no collision geometry, so it cannot be used directly in MuJoCo contact sims).

Example — IsaacLab articulation cfg:

```python
ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    usd_path=...,  # or spawn=UrdfFileCfg(asset_path=".../urdf/MagicBotZ2.urdf")
    ...
)
```

Example — MuJoCo:

```python
import mujoco
model = mujoco.MjModel.from_xml_path("mjcf/MagicBotZ2_hosted.xml")
data = mujoco.MjData(model)
```

---

## `MagicBotZ2.xml` vs `MagicBotZ2_hosted.xml`

Both MJCF files describe the **same robot** (`MagicBotZ2_0623_unitree_style`) —
the `<asset>` mesh list, the full `<body>` tree, all `<inertial>` tags, every
collision geom, every joint axis/limit, and the `<contact><exclude>` pairs are
identical between the two.

The difference is that **`_hosted` wraps that robot in a complete, runnable
MuJoCo scene**, while the plain file is only the bare kinematic fragment:

| Element | `MagicBotZ2.xml` (bare) | `MagicBotZ2_hosted.xml` (hosted) |
|---|---|---|
| `<option>` | `timestep` only — **no gravity**, no integrator | `gravity="0 0 -9.81"`, `integrator="implicitfast"` |
| `<default>` | none | `joint damping="2.0" armature="0.01"`, `motor ctrllimited` |
| `<visual>` | offscreen size only | + headlight, higher offscreen res |
| World `floor` | **none** | ground plane (`friction 1.2`, `condim=4`) + directional light + tracking camera |
| Pelvis base | fixed at origin, **no freejoint** | `pos="0 0 0.706206"` + `<freejoint>` + `<site name="imu">` |
| `<actuator>` | **none** | 31 `<motor>` (torque, `gear=1`, per-joint effort `ctrlrange`) |
| `<sensor>` | **none** | IMU: `framequat` + `gyro` + `accelerometer` on `imu` site |
| `<keyframe>` | **none** | `home` initial pose (38-dim `qpos`: 7 base + 31 joints) |

**In short:** "hosted" = *the robot hosted inside a runnable MuJoCo world* (floor +
floating base + motors + IMU + home pose). The plain `MagicBotZ2.xml` cannot run
standalone — it has no gravity, no actuators, and the base is welded to the world.
It exists as a clean robot-only fragment (useful for `<include>` into another
scene, or as a conversion reference) and is **not referenced by any code** in the
locomotion pipeline.

The hosted file is what the sim2sim / policy-playback scripts load, e.g.:

```python
DEFAULT_Z2_XML = REPO_ROOT / "legged_lab/assets/dreame_lite/z2/mjcf/MagicBotZ2_hosted.xml"
```

---

## Joint-order convention

Joint order matters when bridging a trained policy to MuJoCo. In the MJCF the
joint/`qpos`/`qvel`/`ctrl` order follows the **depth-first body traversal** above
(left leg → right leg → waist → head → left arm → right arm), which is **also** the
`<actuator>` order. The URDF joint order is flat and differs — always re-map by
joint **name** (e.g. via `find_joints(...)`) rather than by index when crossing
between the two.

---

## Credits

- Upstream description package © MagicLab / Magicbot
  (`gitlab.magiclab.top/a2409-magiclitehumanoid/magicbot-z2_description`).
- Collision approximation, hosted-scene wrapper, and MuJoCo actuator/sensor
  wiring added for the `humanoid-terrain-dynamics` AMP locomotion project.

Please refer to the upstream MagicLab repository for the original asset license
and terms of use.
