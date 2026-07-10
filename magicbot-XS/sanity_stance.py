#!/usr/bin/env python3
"""XS stance sanity test — isolate SPAWN-HEIGHT vs PD-STRENGTH.

First run (config A) FAILED at t=0.000s with the knee already touching ground at
the xs.py init pose (pelvis z=1.0). That means the robot is spawned too low
(knee penetrates floor) OR the pose self-collides — which would terminate every
training episode at reset (knee_pitch_link is in terminate_contacts_body_names)
and fully explain the ep_len~1.6 flatline. But it does NOT test PD strength.

This script separates the two:
  1. At pelvis z=1.0, classify the init contact: floor (spawn too low) vs self.
  2. Scan spawn height; find the min z where no terminating body touches the
     floor and at least one foot is down (the true stance height).
  3. At that corrected height, run zero-action PD hold — does it stand? This is
     the actual PD-strength test.

PD/pose/armature identical to sanity_stance.py (from xs.py). Robot mass=60.3 kg.
"""
import mujoco
import numpy as np

XML = r"D:/Desktop_Files/humanoid-terrain-dynamics/magicbot_amp_isaaclab/magicbot-XS/mjcf/MagicBot_XS_floating.xml"
DT = 0.005
DURATION = 5.0

JOINTS = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint",
    "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint", "right_elbow_pitch_joint",
]
DEFAULT_Q = {
    "left_hip_yaw_joint": 0.0, "left_hip_roll_joint": 0.0, "left_hip_pitch_joint": -0.3,
    "left_knee_pitch_joint": 0.6, "left_ankle_pitch_joint": -0.3,
    "right_hip_yaw_joint": 0.0, "right_hip_roll_joint": 0.0, "right_hip_pitch_joint": -0.3,
    "right_knee_pitch_joint": 0.6, "right_ankle_pitch_joint": -0.3,
    "waist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": 0.2, "left_elbow_pitch_joint": 0.3,
    "right_shoulder_pitch_joint": 0.2, "right_elbow_pitch_joint": 0.3,
}
TERMINATE_BODIES = [
    "pelvis", "left_knee_pitch_link", "right_knee_pitch_link",
    "left_elbow_pitch_link", "right_elbow_pitch_link", "waist_yaw_link",
]


def pd_for(name):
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


def set_pose(d, qadr, z):
    for n in JOINTS:
        d.qpos[qadr[n]] = DEFAULT_Q[n]
    d.qpos[0:3] = [0.0, 0.0, z]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m_model, d)


def bname(m, bid):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"world({bid})"


def classify_init(m, d, z):
    """Return list of (bodyA, bodyB, kind) contacts at init for given spawn z."""
    out = []
    term_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in TERMINATE_BODIES}
    for c in range(d.ncon):
        con = d.contact[c]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        kind = "FLOOR" if (b1 == 0 or b2 == 0) else "SELF"
        out.append((bname(m, b1), bname(m, b2), kind))
    term_floor = any(((b1 in term_ids and b2 == 0) or (b2 in term_ids and b1 == 0))
                     for c in range(d.ncon)
                     for (b1, b2) in [(m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2])])
    return out, term_floor


def body_z(m, d):
    rep = ["pelvis", "left_knee_pitch_link", "right_knee_pitch_link",
           "left_ankle_pitch_link", "right_ankle_pitch_link",
           "left_elbow_pitch_link", "right_elbow_pitch_link"]
    return {b: round(float(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)][2]), 3) for b in rep}


def run_hold(label, spawn_z, leg_scale=1.0):
    m, qadr, dadr = fresh_model()
    d = mujoco.MjData(m)
    set_pose(d, qadr, spawn_z)
    mujoco.mj_forward(m, d)
    term_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in TERMINATE_BODIES}
    foot_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_pitch_link"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_pitch_link")}
    zs = []
    first_term = None
    N = int(DURATION / DT)
    for i in range(N):
        d.qfrc_applied[:] = 0.0
        for n in JOINTS:
            kp, kv, eff, _ = pd_for(n)
            if "_hip_" in n or "_knee_" in n or "_ankle_" in n:
                kp *= leg_scale; kv *= leg_scale
            q = d.qpos[qadr[n]]; qd = d.qvel[dadr[n]]
            d.qfrc_applied[dadr[n]] = float(np.clip(kp * (DEFAULT_Q[n] - q) - kv * qd, -eff, eff))
        mujoco.mj_step(m, d)
        zs.append(float(d.qpos[2]))
        for c in range(d.ncon):
            hit = {m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]}
            if first_term is None and (hit & term_ids) and (0 in hit):
                first_term = (i * DT, bname(m, (hit - {0}).pop()))
        if first_term:
            break
    zs = np.array(zs)
    print(f"\n=== {label} (spawn z={spawn_z}) ===")
    print(f"  pelvis z: init {zs[0]:.3f} | t=0.5s {zs[min(99,len(zs)-1)]:.3f} | "
          f"t=2s {zs[min(399,len(zs)-1)]:.3f} | final({len(zs)*DT:.1f}s) {zs[-1]:.3f} | min {zs.min():.3f}@{zs.argmin()*DT:.2f}s")
    if first_term:
        print(f"  >>> FAIL: '{first_term[1]}' hit floor at t={first_term[0]:.3f}s")
    else:
        print(f"  >>> {'PASS (held stance)' if zs.min() > 0.6 else 'BORDERLINE min z=' + str(round(float(zs.min()),3))}")


m_model, _, _ = fresh_model()  # module-level for set_pose helper

if __name__ == "__main__":
    print(f"mujoco {mujoco.__version__} | robot mass=60.3 kg | PD from xs.py")
    # 1) body heights + contact classification at the TRAINING spawn height z=1.0
    m, qadr, _ = fresh_model()
    d = mujoco.MjData(m)
    set_pose(d, qadr, 1.0)
    print("\n--- init at TRAINING spawn z=1.0 ---")
    print("  body z:", body_z(m, d))
    cons, term_floor = classify_init(m, d, 1.0)
    print("  init contacts:", cons if cons else "(none)")
    print(f"  terminating body touching FLOOR at spawn? {term_floor}")

    # 2) height scan
    print("\n--- spawn height scan (no terminate-on-floor, foot down) ---")
    best = None
    for z in np.arange(1.00, 1.51, 0.05):
        d2 = mujoco.MjData(m)
        set_pose(d2, qadr, float(z))
        _, tf = classify_init(m, d2, float(z))
        foot_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_pitch_link"),
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_pitch_link")}
        foot_down = any((b1 in foot_ids or b2 in foot_ids)
                        for c in range(d2.ncon)
                        for (b1, b2) in [(m.geom_bodyid[d2.contact[c].geom1], m.geom_bodyid[d2.contact[c].geom2])])
        flag = "OK stance" if (not tf and foot_down) else ("term-floor" if tf else "no-foot")
        print(f"  z={z:.2f}: {flag}")
        if best is None and (not tf) and foot_down:
            best = float(z)
    print(f"  -> min clean stance height = {best}")

    # 3) PD-hold test at corrected height — stiffness sweep to separate
    #    "PD too soft (tunable)" from "stance/CoM fundamentally broken".
    if best is not None:
        for s in (1.0, 2.0, 4.0, 8.0):
            run_hold(f"leg kp/kv x{s:g}", best, leg_scale=s)
