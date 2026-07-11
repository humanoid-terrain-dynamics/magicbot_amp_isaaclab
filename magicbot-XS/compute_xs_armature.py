"""XS per-joint PD from URDF link inertias + torque-feasible natural frequency.

Method (user-spec, 2026-07-10):
  1. armature[j] = child link inertia about the joint axis (URDF, UNCHANGED):
       a . I_com . a  +  m * |c_perp|^2     (parallel axis CoM -> axis line)
  2. per-joint natural frequency w_n in [4, 10] Hz, back-computed from the torque
     limit so the stiffness term saturates exactly at a chosen max tracking error dTh:
       w_n = clamp( sqrt(E / (armature * dTh)), 4*2pi, 10*2pi )     [rad/s]
  3. KP = armature * w_n^2          (back-computed from torque limit)
     KD = 2 * zeta * armature * w_n   (zeta = 2.0)
  4. sat_error = E / KP  (position error at which torque hits the effort limit)

dTh (DELTA_THETA) is the only knob -- the max tracking error (rad) at which a joint is
allowed to use its full torque budget. 0.3 rad default; raise it to lower heavy-joint w_n.

(T-N curve + torque/power penalty rewards are a separate xs_run_cfg change, not PD.)
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

URDF = "legged_lab/assets/dreame_lite/xs/urdf/MagicBot_XS_202605-V02.urdf"
NATURAL_FREQ_MAX_HZ = 10.0
NATURAL_FREQ_MIN_HZ = 4.0
W_MAX = NATURAL_FREQ_MAX_HZ * 2.0 * math.pi
W_MIN = NATURAL_FREQ_MIN_HZ * 2.0 * math.pi
DAMPING_RATIO = 2.0
DELTA_THETA = 0.3  # rad — max tracking error at which torque reaches effort limit

EFFORT = {"hip": 120.0, "knee": 140.0, "ankle": 60.0, "waist": 100.0, "arm": 40.0}


def effort_for(jname: str) -> float:
    if "hip" in jname:
        return EFFORT["hip"]
    if "knee" in jname:
        return EFFORT["knee"]
    if "ankle" in jname:
        return EFFORT["ankle"]
    if "waist" in jname:
        return EFFORT["waist"]
    if "shoulder" in jname or "elbow" in jname:
        return EFFORT["arm"]
    return float("nan")


def pattern(jname: str) -> str:
    """left/right-agnostic regex key (e.g. .*_hip_pitch_joint)."""
    return ".*" + jname[len("left"):] if jname.startswith("left") else (
        ".*" + jname[len("right"):] if jname.startswith("right") else jname)


def main() -> None:
    root = ET.parse(URDF).getroot()
    links = {}
    for l in root.findall("link"):
        ine = l.find("inertial")
        if ine is None:
            continue
        mass = float(ine.find("mass").get("value"))
        o = ine.find("origin")
        c = np.array([float(x) for x in o.get("xyz").split()]) if o is not None and o.get("xyz") else np.zeros(3)
        ii = ine.find("inertia")
        ixx, iyy, izz = float(ii.get("ixx")), float(ii.get("iyy")), float(ii.get("izz"))
        ixy, ixz, iyz = float(ii.get("ixy")), float(ii.get("ixz")), float(ii.get("iyz"))
        Icom = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        links[l.get("name")] = (mass, c, Icom)

    rows = []
    for j in root.findall("joint"):
        if j.get("type") != "revolute":
            continue
        name = j.get("name")
        child = j.find("child").get("link")
        axis = np.array([float(x) for x in j.find("axis").get("xyz").split()])
        axis = axis / np.linalg.norm(axis)
        mass, c, Icom = links[child]
        c_perp = c - np.dot(c, axis) * axis
        armature = float(axis @ Icom @ axis) + mass * float(np.dot(c_perp, c_perp))
        E = effort_for(name)
        w_feasible = math.sqrt(E / (armature * DELTA_THETA))
        w = min(W_MAX, max(W_MIN, w_feasible))
        hz = w / (2 * math.pi)
        kp = armature * w**2
        kd = 2.0 * DAMPING_RATIO * armature * w
        sat = E / kp
        rows.append((name, child, mass, armature, hz, kp, kd, E, sat))

    print(f"dTh = {DELTA_THETA} rad | w_n in [{NATURAL_FREQ_MIN_HZ}, {NATURAL_FREQ_MAX_HZ}] Hz | zeta = {DAMPING_RATIO}")
    print(f"{'joint':30s} {'mass':>6s} {'armature':>10s} {'w_n[Hz]':>8s} {'KP':>9s} {'KD':>7s} {'effort':>7s} {'sat_err':>8s}")
    print("-" * 92)
    for name, _, mass, armature, hz, kp, kd, E, sat in rows:
        print(f"{name:30s} {mass:6.2f} {armature:10.6f} {hz:8.2f} {kp:9.2f} {kd:7.3f} {E:7.1f} {sat:8.3f}")

    # collapse symmetric L/R into regex-keyed dicts (averaged)
    by_pat = {}
    for name, _, _, armature, hz, kp, kd, _, _ in rows:
        p = pattern(name)
        by_pat.setdefault(p, []).append((armature, hz, kp, kd))
    print("\n=== xs.py-ready (regex keys; KP/KD derived from armature + w_n) ===")
    print("XS_ARMATURE = {")
    for p, vals in by_pat.items():
        a = sum(v[0] for v in vals) / len(vals)
        print(f"    {p!r}: {a:.6f},")
    print("}")
    print("XS_OMEGA_HZ = {")
    for p, vals in by_pat.items():
        h = sum(v[1] for v in vals) / len(vals)
        print(f"    {p!r}: {h:.4f},")
    print("}")


if __name__ == "__main__":
    main()
