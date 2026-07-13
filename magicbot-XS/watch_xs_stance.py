#!/usr/bin/env python3
"""XS stance viewer — load the MJCF and WATCH why the robot falls.

The shipped `mjcf/MagicBot_XS_floating.xml` has NO actuators (visual-viewer
build), so PD is injected here as `qfrc_applied` — identical gains/armature to
`sanity_stance.py` / `xs.py`.

This script answers "why can't XS stand stably?" in three visible layers:

  1. SPAWN  — at the training pose (pelvis z=1.0) both KNEES are already in
              floor contact at t=0. knee_pitch_link is a terminate body, so a
              training episode dies on reset (the ep_len~1.6 flatline).
  2. GEOMETRY — the whole-robot CoM projects BEHIND the foot heel (torso-
              dominated: the 18 kg waist link CoM sits behind the hip). It is
              an unstable inverted pendulum that tips backward.
  3. DROP   — even at the corrected clean-stance height, passive PD only holds
              joint *angles*; with zero active balance the floating base still
              topples backward in ~1 s. Stiffer legs do not help (they jerk
              the free base).

Usage:
  python watch_xs_stance.py                 # viewer: balanced pose, watch fall
  python watch_xs_stance.py --pose old      # the broken training pose (z=1.0)
  python watch_xs_stance.py --no-viewer     # headless metrics only
  python watch_xs_stance.py --speed 0.25    # slow-mo (realtime factor)
"""
import argparse
import time

import mujoco
import numpy as np

XML = r"D:/Desktop_Files/humanoid-terrain-dynamics/magicbot_amp_isaaclab/magicbot-XS/mjcf/MagicBot_XS_floating.xml"
DT = 0.002  # sim seconds per step (MuJoCo default; stable for contact)

JOINTS = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint",
    "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint", "right_elbow_pitch_joint",
]

# Two poses: the OLD broken training pose and the rebalanced (CoM-over-foot) pose.
POSES = {
    "old": dict(  # the pose that flatlined xs_run (pelvis z=1.0, knee in floor)
        z=1.0,
        q=dict(left_hip_pitch_joint=-0.3, right_hip_pitch_joint=-0.3,
               left_knee_pitch_joint=0.6, right_knee_pitch_joint=0.6,
               left_ankle_pitch_joint=-0.3, right_ankle_pitch_joint=-0.3,
               left_shoulder_pitch_joint=0.2, right_shoulder_pitch_joint=0.2,
               left_elbow_pitch_joint=0.3, right_elbow_pitch_joint=0.3)),
    "balanced": dict(  # CoM brought over the sole; flat foot, knee not in floor
        z=1.08,
        q=dict(left_hip_pitch_joint=-0.04, right_hip_pitch_joint=-0.04,
               left_knee_pitch_joint=0.30, right_knee_pitch_joint=0.30,
               left_ankle_pitch_joint=-0.26, right_ankle_pitch_joint=-0.26,
               left_shoulder_pitch_joint=0.2, right_shoulder_pitch_joint=0.2,
               left_elbow_pitch_joint=0.3, right_elbow_pitch_joint=0.3)),
    "seed010": dict(  # seed010 stand-bootstrap searched idle pose (best passive hold)
        z=1.04,
        q=dict(left_hip_pitch_joint=-0.05, right_hip_pitch_joint=-0.05,
               left_knee_pitch_joint=0.55, right_knee_pitch_joint=0.55,
               left_ankle_pitch_joint=-0.50, right_ankle_pitch_joint=-0.50,
               left_shoulder_pitch_joint=0.2, right_shoulder_pitch_joint=0.2,
               left_elbow_pitch_joint=0.3, right_elbow_pitch_joint=0.3)),
}
ZERO_Q = {n: 0.0 for n in JOINTS}

TERMINATE_BODIES = [
    "pelvis", "left_knee_pitch_link", "right_knee_pitch_link",
    "left_elbow_pitch_link", "right_elbow_pitch_link", "waist_yaw_link",
]


def pd_for(name):
    """(kp, kv, effort, armature) per joint group, identical to xs.py."""
    if "_hip_" in name:
        return (100.3, 6.38, 120.0, 0.0508)
    if "_knee_" in name:
        return (113.1, 7.20, 140.0, 0.0286)
    if "_ankle_" in name:
        return (118.7, 7.55, 60.0, 0.0301)
    if "waist" in name:
        return (113.1, 7.20, 100.0, 0.0286)
    return (24.9, 1.59, 40.0, 0.00631)


def fresh_model():
    m = mujoco.MjModel.from_xml_path(XML)
    m.opt.timestep = DT
    jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS}
    qadr = {n: m.jnt_qposadr[jid[n]] for n in JOINTS}
    dadr = {n: m.jnt_dofadr[jid[n]] for n in JOINTS}
    for n in JOINTS:
        m.dof_armature[dadr[n]] = pd_for(n)[3]
    return m, qadr, dadr


def set_pose(m, d, qadr, pose):
    q = dict(ZERO_Q); q.update(pose["q"])
    for n in JOINTS:
        d.qpos[qadr[n]] = q[n]
    d.qpos[0:3] = [0.0, 0.0, pose["z"]]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # identity quat (wxyz)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def apply_pd(m, d, qadr, dadr, target_q):
    """Zero-action PD: tau = clip(kp*(q_target - q) - kv*qd, -eff, +eff)."""
    d.qfrc_applied[:] = 0.0
    for n in JOINTS:
        kp, kv, eff, _ = pd_for(n)
        q = d.qpos[qadr[n]]; qd = d.qvel[dadr[n]]
        d.qfrc_applied[dadr[n]] = float(np.clip(kp * (target_q[n] - q) - kv * qd, -eff, eff))


def sole_x_extent(m, d, body_name, sole_tol=0.015):
    """World-x [heel, toe] of the ankle's actual SOLE (lowest contact strip).

    Takes the collision mesh, transforms all verts to world, keeps only those
    within `sole_tol` (15 mm) of the lowest point, and returns their x-range.
    This is the true foot support polygon — NOT the whole-foot mesh (which
    includes the vertical ankle housing and would overstate the support).
    Returns (None, None) if the body has no collision mesh.
    """
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    wv_all = []
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] != bid:
            continue
        if m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0:
            continue  # visual-only geom
        if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]
            adr = int(m.mesh_vertadr[mid]); n = int(m.mesh_vertnum[mid])
            vert = np.array(m.mesh_vert[adr:adr + n])  # already (n, 3)
            gp = d.geom_xpos[gid]; gm = np.array(d.geom_xmat[gid]).reshape(3, 3)
            wv_all.append(vert @ gm.T + gp)
    if not wv_all:
        return None, None
    wv = np.vstack(wv_all)
    z_min = wv[:, 2].min()
    sole = wv[wv[:, 2] < z_min + sole_tol]
    return float(sole[:, 0].min()), float(sole[:, 0].max())


def geometry_report(m, d, pose_name):
    """CoM-vs-support-polygon + init contact classification (the 'why')."""
    com_x, com_y, com_z = d.subtree_com[1]  # body 1 = pelvis = whole robot
    total_mass = float(m.body_subtreemass[1])
    lh, lt = sole_x_extent(m, d, "left_ankle_pitch_link")
    rh, rt = sole_x_extent(m, d, "right_ankle_pitch_link")
    heel_x = min(lh, rh); toe_x = max(lt, rt)

    term_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in TERMINATE_BODIES}
    init_contacts, term_floor = [], False
    for c in range(d.ncon):
        con = d.contact[c]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or "world"
        if b1 == 0 or b2 == 0:
            init_contacts.append(sorted([n1, n2])[1] if (b1 == 0) ^ (b2 == 0) else n1)
            if (b1 in term_ids and b2 == 0) or (b2 in term_ids and b1 == 0):
                term_floor = True

    print(f"\n--- GEOMETRY @ pose='{pose_name}' (pelvis z={d.qpos[2]:.3f}) ---")
    print(f"  robot mass                : {total_mass:.2f} kg")
    print(f"  whole-robot CoM  (x,z)    : ({com_x*1000:+.1f}, {com_z:.3f}) mm/m  (x rel. pelvis origin)")
    print(f"  left  sole x-extent       : [{lh*1000:+.1f}(heel), {lt*1000:+.1f}(toe)] mm")
    print(f"  right sole x-extent       : [{rh*1000:+.1f}(heel), {rt*1000:+.1f}(toe)] mm")
    print(f"  support polygon  x-range  : [{heel_x*1000:+.1f}(heel), {toe_x*1000:+.1f}(toe)] mm")
    gap = com_x - heel_x
    if com_x < heel_x:
        print(f"  >> CoM is {abs(gap)*1000:.1f} mm BEHIND the heel  -> tips BACKWARD (unstable)")
    elif com_x > toe_x:
        print(f"  >> CoM is {(com_x-toe_x)*1000:.1f} mm forward of the toe -> tips FORWARD (unstable)")
    elif abs(com_x - heel_x) < 0.030 or abs(com_x - toe_x) < 0.030:
        side = "heel" if abs(com_x - heel_x) < abs(com_x - toe_x) else "toe"
        print(f"  >> CoM is within 30 mm of the {side} edge -> MARGINAL (still tips once it moves)")
    else:
        print(f"  >> CoM is {(com_x-heel_x)*1000:+.1f} mm from heel, inside the polygon "
              f"(statically OK, but a 1 m inverted pendulum still falls without active balance)")
    print(f"  init floor contacts       : {sorted(set(init_contacts)) if init_contacts else '(none)'}")
    print(f"  terminating body on floor?: {term_floor}"
          + ("  <<< instant episode death" if term_floor else ""))
    return term_floor


def first_floor_hit(m, d):
    """Name of the first non-foot body to hit the floor this step, or None."""
    foot_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_pitch_link"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_pitch_link")}
    for c in range(d.ncon):
        b1, b2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
        if b1 == 0 or b2 == 0:  # floor contact
            other = b2 if b1 == 0 else b1
            if other not in foot_ids:
                return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other)
    return None


def run_viewer(m, qadr, dadr, pose, pose_name, speed):
    import mujoco.viewer
    target = dict(ZERO_Q); target.update(pose["q"])
    d = mujoco.MjData(m)
    set_pose(m, d, qadr, pose)
    print(f"\n>>> viewer: pose='{pose_name}' @ z={pose['z']}, speed={speed}x realtime")
    print("    (red marker = CoM; yellow points = contacts. Close window to quit.)")
    with mujoco.viewer.launch_passive(m, d) as v:
        # visualize CoM + contacts so the instability is visible
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        v.cam.lookat[:] = [0.0, 0.0, 0.6]; v.cam.distance = 3.0; v.cam.elevation = -10
        wall0 = time.time(); sim_t = 0.0; hit = None
        while v.is_running():
            apply_pd(m, d, qadr, dadr, target)
            mujoco.mj_step(m, d)
            sim_t += DT
            v.sync()
            if hit is None:
                hit = first_floor_hit(m, d)
                if hit:
                    print(f"  [t={sim_t:.2f}s] first non-foot floor contact: {hit}  (pelvis z={d.qpos[2]:.3f})")
            # realtime pacing
            wall_dt = time.time() - wall0
            if sim_t / speed > wall_dt:
                time.sleep(min(0.02, sim_t / speed - wall_dt))
            if d.qpos[2] < 0.35 or sim_t > 8.0:
                if d.qpos[2] < 0.35:
                    print(f"  [t={sim_t:.2f}s] pelvis z={d.qpos[2]:.3f} < 0.35 -> fallen, exiting.")
                break
    print(f"  result: {'toppled (' + hit + ' hit floor)' if hit else 'held stance'} "
          f"after {sim_t:.2f}s, final pelvis z={d.qpos[2]:.3f}")


def run_headless(m, qadr, dadr, pose, pose_name, duration=5.0):
    target = dict(ZERO_Q); target.update(pose["q"])
    d = mujoco.MjData(m)
    set_pose(m, d, qadr, pose)
    hit = None; N = int(duration / DT); samples = []
    for i in range(N):
        apply_pd(m, d, qadr, dadr, target)
        mujoco.mj_step(m, d)
        t = i * DT
        if i % 50 == 0:  # every 0.1 s
            w, x, y, z = d.qpos[3:7]  # wxyz
            pitch_deg = float(np.degrees(np.arcsin(np.clip(2*(w*y - x*z), -1, 1))))  # about y (sagittal)
            samples.append((t, d.qpos[2], pitch_deg))
        if hit is None:
            hit = first_floor_hit(m, d)
            if hit:
                print(f"  [t={t:.2f}s] first non-foot floor contact: {hit}")
    print(f"\n  pelvis z / base pitch (deg) over time:")
    for t, z, rp in samples:
        print(f"    t={t:.1f}s  z={z:.3f}  pitch={rp:+.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose", choices=list(POSES), default="balanced")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5, help="realtime factor (0.25=slow-mo)")
    args = ap.parse_args()

    m, qadr, dadr = fresh_model()
    print(f"mujoco {mujoco.__version__} | nq={m.nq} njnt={m.njnt} | robot mass={m.body_subtreemass[1]:.2f} kg")

    d = mujoco.MjData(m)
    set_pose(m, d, qadr, POSES[args.pose])
    geometry_report(m, d, args.pose)

    if args.no_viewer:
        print(f"\n--- DROP test (headless, zero-action PD, pose='{args.pose}') ---")
        run_headless(m, qadr, dadr, POSES[args.pose], args.pose)
    else:
        run_viewer(m, qadr, dadr, POSES[args.pose], args.pose, args.speed)


if __name__ == "__main__":
    main()
