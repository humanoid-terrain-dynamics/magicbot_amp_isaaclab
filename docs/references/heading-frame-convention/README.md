# Heading Frame Convention

Robot-specific notes for command-facing `vx / vy / wz` presentation live in this folder.

Naming:

- `xs.md`: MagicBot XS
- `z1.md`: MagicBot Z1
- `z2.md`: reserved for future Z2 notes

Shared rule:

- `vx`: forward planar velocity in the robot heading frame
- `vy`: lateral planar velocity in the robot heading frame
- `wz`: root/base yaw angular velocity

If a script also wants to describe circular path motion of the full-body trajectory, expose it
as a separate metric such as `traj_wz` rather than replacing the command-facing `wz`.
