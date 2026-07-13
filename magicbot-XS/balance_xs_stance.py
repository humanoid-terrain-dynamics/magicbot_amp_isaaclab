#!/usr/bin/env python3
"""XS ACTIVE balance stance — a LIPM/ZMP ankle-strategy balancer that actually
stands the robot, to (a) prove the physics layer is fine and (b) generate a
*dynamically balancing* reference trajectory usable as an AMP prior.

Why this exists: passive PD holds ~1.3-2.5 s then falls (see watch_xs_stance.py).
Standing a 60 kg inverted pendulum needs ACTIVE balance: drive the Center of
Pressure (CoP) under the CoM every step. The policy must LEARN this; this
model-based controller is the teacher / prior source, not the deploy policy.

Controller (per horizontal axis, sagittal x + lateral y):
  LIPM:   x_ddot = (g/h) (x_com - x_zmp)
  ZMP ref via PD on the CoM:
          zmp_ref = com + (h/g) ( Kp*(com_des - com) - Kd*com_vel )
          clamp zmp_ref into the foot support polygon (else the foot rolls)
  Ankle torque realizing that CoP:
          tau_ankle = m*g * (zmp_ref - ankle_center)   [sagittal: ankle_pitch,
                                                        lateral:  ankle_roll]
  plus nominal PD on every joint to hold the seed010 idle pose.

Usage:
  python balance_xs_stance.py                 # sweep gains, print the winner
  python balance_xs_stance.py --viewer        # watch the winner stand
  python balance_xs_stance.py --record stand.pkl --seconds 8   # dump trajectory
"""
import argparse

import mujoco
import mujoco.viewer  # imported at module level so it doesn't shadow `mujoco` in main()
import numpy as np

XML = r"D:/Desktop_Files/humanoid-terrain-dynamics/magicbot_amp_isaaclab/magicbot-XS/mjcf/MagicBot_XS_floating.xml"
DT = 0.002
G = 9.81

JOINTS = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint",
    "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint", "right_elbow_pitch_joint",
]
# seed010 searched idle pose (best static CoM, ~2.5 s passive hold)
POSE = dict(z=1.04, left_hip_pitch_joint=-0.05, right_hip_pitch_joint=-0.05,
            left_knee_pitch_joint=0.55, right_knee_pitch_joint=0.55,
            left_ankle_pitch_joint=-0.50, right_ankle_pitch_joint=-0.50,
            left_shoulder_pitch_joint=0.2, right_shoulder_pitch_joint=0.2,
            left_elbow_pitch_joint=0.3, right_elbow_pitch_joint=0.3)
ZERO_Q = {n: 0.0 for n in JOINTS}


def pd_for(name):
    if "_hip_" in name:   return (100.3, 6.38, 120.0, 0.0508)
    if "_knee_" in name:  return (113.1, 7.20, 140.0, 0.0286)
    if "_ankle_" in name: return (118.7, 7.55, 60.0, 0.0301)
    if "waist" in name:   return (113.1, 7.20, 100.0, 0.0286)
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


def set_pose(m, d, qadr):
    q = dict(ZERO_Q); q.update(POSE)
    for n in JOINTS:
        d.qpos[qadr[n]] = q[n]
    d.qpos[0:3] = [0.0, 0.0, POSE["z"]]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def sole_x_extent(m, d, body, tol=0.015):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    wv_all = []
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] != bid or (m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0):
            continue
        if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]
            adr = int(m.mesh_vertadr[mid]); n = int(m.mesh_vertnum[mid])
            vert = np.array(m.mesh_vert[adr:adr + n])
            gp = d.geom_xpos[gid]; gm = np.array(d.geom_xmat[gid]).reshape(3, 3)
            wv_all.append(vert @ gm.T + gp)
    wv = np.vstack(wv_all); z_min = wv[:, 2].min()
    sole = wv[wv[:, 2] < z_min + tol]
    return float(sole[:, 0].min()), float(sole[:, 1].min()), float(sole[:, 1].max()), float(sole[:, 0].max())


def com_balance_torque(m, d, qadr, dadr, ankle_mid_xy, com, com_vel, Kp, Kd):
    """Jacobian-transpose CoM balancer: virtual spring-damper pulling the
    whole-robot CoM toward `ankle_mid_xy` (over the support). Returns a dict
    {joint_name: balance_torque}. Distributes the correction across ankle,
    knee, and hip automatically via the COM Jacobian — far more authority than
    ankle-only ZMP for a heavy-torso robot with weak ankles.
    `com_vel` is passed in (finite-differenced) — do NOT use d.subtree_linvel,
    which is stale between mj_step calls and silently zeroes the damping."""
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, jacp, 1)          # whole-robot COM Jacobian
    fx = Kp * (ankle_mid_xy[0] - com[0]) - Kd * com_vel[0]
    fy = Kp * (ankle_mid_xy[1] - com[1]) - Kd * com_vel[1]
    fxy = np.clip([fx, fy], -800.0, 800.0)          # cap virtual force
    # generalized force from a virtual horizontal force at the COM, actuated dofs only
    tau_all = jacp[0, 6:] * fxy[0] + jacp[1, 6:] * fxy[1]   # skip 6 free-joint dofs
    return {n: float(tau_all[k]) for k, n in enumerate(JOINTS)}


def run(m, qadr, dadr, Kp, Kd, sign, duration=6.0, record=False, verbose=False):
    """Active CoM Jacobian-transpose balancer. Returns (min_pelvis_z, held_until_s, traj)."""
    d = mujoco.MjData(m)
    set_pose(m, d, qadr)
    # Target = CENTER of the support polygon (mid-foot), NOT the ankle joint.
    # Pulling CoM to the ankle joint (which sits behind mid-foot) makes the
    # robot topple backward off the heel. Centering maximizes the stability margin.
    lh_x, lh_y, lt_y, lt_x = sole_x_extent(m, d, "left_ankle_pitch_link")
    rh_x, rh_y, rt_y, rt_x = sole_x_extent(m, d, "right_ankle_pitch_link")
    foot_center = np.array([(min(lh_x, rh_x) + max(lt_x, rt_x)) / 2.0,
                            (min(lh_y, rh_y) + max(lt_y, rt_y)) / 2.0])
    target = dict(ZERO_Q); target.update(POSE)
    traj = [] if record else None
    held_until = 0.0
    prev_com = np.array(d.subtree_com[1]); prev_set = False
    N = int(duration / DT)
    for i in range(N):
        com = np.array(d.subtree_com[1])
        com_vel = (com - prev_com) / DT if prev_set else np.zeros(3)
        prev_com = com; prev_set = True
        d.qfrc_applied[:] = 0.0
        for n in JOINTS:
            kp, kv, eff, _ = pd_for(n)
            q = d.qpos[qadr[n]]; qd = d.qvel[dadr[n]]
            d.qfrc_applied[dadr[n]] = float(np.clip(kp * (target[n] - q) - kv * qd, -eff, eff))
        bal = com_balance_torque(m, d, qadr, dadr, foot_center, com, com_vel, Kp, Kd)
        for n in JOINTS:
            eff = pd_for(n)[2]
            d.qfrc_applied[dadr[n]] += float(np.clip(sign * bal[n], -eff, eff))
        mujoco.mj_step(m, d)
        if d.qpos[2] > 0.70:
            held_until = (i + 1) * DT
        if verbose and i % 100 == 0:
            print(f"    t={i*DT:.2f}s  z={d.qpos[2]:.3f}  com_x={com[0]*1000:+6.1f}mm "
                  f"vx={com_vel[0]*1000:+6.1f}mm/s  err={com[0]-foot_center[0]:+.4f}")
        if record:
            traj.append((i * DT, float(d.qpos[2]), float(d.qpos[0]), float(com[0]), float(com[1])))
        if d.qpos[2] < 0.30 and i * DT > 0.5:
            break
    return float(d.qpos[2]), held_until, traj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--record", metavar="stand.pkl")
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()

    m, qadr, dadr = fresh_model()
    print(f"mujoco {mujoco.__version__} | mass={m.body_subtreemass[1]:.1f} kg | seed010 idle pose")
    print("Sweeping CoM Jacobian-transpose gains (Kp [N/m], Kd [N·s/m], sign) ...")
    best = None
    for Kp in (400.0, 800.0, 1500.0):
        for Kd in (80.0, 200.0, 400.0):
            for sign in (1.0, -1.0):
                _, held, _ = run(m, qadr, dadr, Kp, Kd, sign, duration=4.0)
                tag = f"Kp={Kp:4.1f} Kd={Kd:3.1f} sign={sign:+.0f}"
                print(f"  {tag}  -> held {held:5.2f}s")
                if best is None or held > best[0]:
                    best = (held, Kp, Kd, sign)
    held, Kp, Kd, sign = best
    print(f"\nWINNER: Kp={Kp} Kd={Kd} sign={sign:+.0f}  (held {held:.2f}s in the 4s probe)")

    if args.record:
        zfin, held2, traj = run(m, qadr, dadr, Kp, Kd, sign, duration=args.seconds, record=True)
        import pickle
        with open(args.record, "wb") as f:
            pickle.dump({"dt": DT, "Kp": Kp, "Kd": Kd, "sign": sign,
                         "rows": traj, "final_z": zfin, "held": held2}, f)
        print(f"recorded {len(traj)} frames -> {args.record}  (final z={zfin:.3f}, held {held2:.2f}s)")

    if args.viewer:
        import time
        target = dict(ZERO_Q); target.update(POSE)
        d = mujoco.MjData(m); set_pose(m, d, qadr)
        bid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        ank_l, ank_r = bid("left_ankle_pitch_link"), bid("right_ankle_pitch_link")
        lh_x, lh_y, lt_y, lt_x = sole_x_extent(m, d, "left_ankle_pitch_link")
        rh_x, rh_y, rt_y, rt_x = sole_x_extent(m, d, "right_ankle_pitch_link")
        foot_center = np.array([(min(lh_x, rh_x) + max(lt_x, rt_x)) / 2.0,
                                (min(lh_y, rh_y) + max(lt_y, rt_y)) / 2.0])
        prev_com = np.array(d.subtree_com[1]); prev_set = False
        print(f"\nviewer: active CoM balancer @ Kp={Kp} Kd={Kd} sign={sign:+.0f}. Close window to quit.")
        with mujoco.viewer.launch_passive(m, d) as v:
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            v.cam.lookat[:] = [0.0, 0.0, 0.6]; v.cam.distance = 3.0; v.cam.elevation = -10
            t0 = time.time(); sim_t = 0.0
            while v.is_running() and sim_t < args.seconds:
                com = np.array(d.subtree_com[1])
                com_vel = (com - prev_com) / DT if prev_set else np.zeros(3)
                prev_com = com; prev_set = True
                d.qfrc_applied[:] = 0.0
                for n in JOINTS:
                    kp, kv, eff, _ = pd_for(n)
                    q = d.qpos[qadr[n]]; qd = d.qvel[dadr[n]]
                    d.qfrc_applied[dadr[n]] = float(np.clip(kp * (target[n] - q) - kv * qd, -eff, eff))
                bal = com_balance_torque(m, d, qadr, dadr, foot_center, com, com_vel, Kp, Kd)
                for n in JOINTS:
                    eff = pd_for(n)[2]
                    d.qfrc_applied[dadr[n]] += float(np.clip(sign * bal[n], -eff, eff))
                mujoco.mj_step(m, d); sim_t += DT; v.sync()
                wall = time.time() - t0
                if sim_t > wall:
                    time.sleep(min(0.01, sim_t - wall))
            print(f"viewer done: sim_t={sim_t:.2f}s final pelvis z={d.qpos[2]:.3f}")


if __name__ == "__main__":
    main()
