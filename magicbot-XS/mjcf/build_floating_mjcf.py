#!/usr/bin/env python3
"""Generate a floating-base MJCF for MagicBot XS from its URDF.

The shipped `MagicBot_XS_202605-V02.urdf` compiles in MuJoCo as a *fixed-base*
model (root link welded to world), which cannot show locomotion translating
across the ground. This script loads the URDF via `mujoco.MjSpec`, adds a free
joint to the `pelvis` root body, and writes out a self-contained MJCF whose
meshes resolve relative to `../meshes/` (so the whole `magicbot-XS/` tree is
portable). Output: `MagicBot_XS_floating.xml` next to this script.

Run:
    python magicbot-XS/mjcf/build_floating_mjcf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco as mj

HERE = Path(__file__).resolve().parent
XS_ROOT = HERE.parent                       # magicbot-XS/
URDF_PATH = XS_ROOT / "urdf" / "MagicBot_XS_202605-V02.urdf"
MESHES_DIR = XS_ROOT / "meshes"
OUT_PATH = HERE / "MagicBot_XS_floating.xml"

# Replace the ROS `package://` URI with the absolute meshes dir so MjSpec can
# resolve the STL files while compiling; the absolute prefix is rewritten back to
# the portable `../meshes/` relative form in the emitted XML.
PACKAGE_PREFIX = "package://MagicBot_XS_202605-V02/meshes/"
REL_PREFIX = "../meshes/"


def build() -> str:
    urdf_text = URDF_PATH.read_text(encoding="utf-8")
    abs_prefix = MESHES_DIR.as_posix() + "/"
    urdf_text = urdf_text.replace(PACKAGE_PREFIX, abs_prefix)

    spec = mj.MjSpec.from_string(urdf_text)
    pelvis = spec.worldbody.bodies[0]
    if pelvis.name != "pelvis":
        raise RuntimeError(f"Expected pelvis as URDF root body, got {pelvis.name!r}")
    pelvis.add_joint(name="root_free", type=mj.mjtJoint.mjJNT_FREE)

    # Add a large visual ground plane so the floating-base walk is legible against
    # a reference floor. The viewer only does mj_forward (no contact dynamics), so
    # the plane is purely visual.
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[20.0, 20.0, 0.1],
        pos=[0.0, 0.0, 0.0],
        rgba=[0.12, 0.13, 0.16, 1.0],
        group=0,
    )
    spec.worldbody.add_light(pos=[0.0, 0.0, 3.0], dir=[0.0, 0.0, -1.0])

    model = spec.compile()
    if model.nq != 22 or model.njnt != 16:
        raise RuntimeError(f"Unexpected floating model: nq={model.nq} njnt={model.njnt} (want 22/16)")

    xml = spec.to_xml()
    # MjSpec may emit mesh filenames under a <compiler meshdir=...>; rewrite the
    # absolute prefix used during compilation back to the portable relative form.
    xml = xml.replace(abs_prefix, REL_PREFIX)
    return xml


def main() -> int:
    xml = build()
    OUT_PATH.write_text(xml, encoding="utf-8")

    # Verify by reloading from the final location and checking the joint order.
    model = mj.MjModel.from_xml_path(str(OUT_PATH))
    joint_names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    print(f"wrote {OUT_PATH}  (nq={model.nq}, njnt={model.njnt})")
    print("joint order:", joint_names)
    assert joint_names[0] == "root_free"
    assert joint_names[1:] == [
        "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
        "left_knee_pitch_joint", "left_ankle_pitch_joint",
        "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
        "right_knee_pitch_joint", "right_ankle_pitch_joint",
        "waist_yaw_joint", "left_shoulder_pitch_joint", "left_elbow_pitch_joint",
        "right_shoulder_pitch_joint", "right_elbow_pitch_joint",
    ], "hinge joint order does not match pkl dof column order"
    print("OK: floating base + 15 hinges in pkl dof order")
    return 0


if __name__ == "__main__":
    sys.exit(main())
