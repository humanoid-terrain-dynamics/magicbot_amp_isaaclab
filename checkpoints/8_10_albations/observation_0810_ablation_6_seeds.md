seed007_a_m7000：vx = 1.0 笔直，在 vx = 1.0, vy = 0.5，vx 跟踪差，仅0.3
seed007_b_m5000：vx drift严重，完全废弃
seed007_orig_m6000, m10000：vx 跟随好，但drift依旧存在
seed008_a_m8000，m10000：vx 有drift，在倒退走的时候vx drift 尤明显，原地转向wz = 1.5 内侧腿是不抬的
seed008_b_m6000：vx drift存在，vy 并腿太严重，真机有可能摔，feet_y_distance在 vy 时是否考虑生效
seed008_orig_m10000：查询下symmetry，vx = 0.5低速时似乎左右脚支撑不一致，vx = 1.5 时候有快慢脚stomp

整体：抬腿可以更高，feet_clearance target height 0.14 （或许可以改成0.25），0 0 0 会feet_slip

目测最优：seed007_a_m7000


