# 8/10 大步长 × 自适应步频消融 — Checkpoints

> 6-run 3×2 ablation（seed007 固定大步长 × seed008 命令自适应步频，× 三种速度跟踪结构）。
> 拉取自 `magic4090-tailscale:/data0/phh/magicbot_amp_isaaclab/logs/`，全部 md5 校验一致。
> 训练仍在服务器上继续至 15000 iter；以下为已拉回的本地产物。

## 目录

全部位于 `checkpoints/8_10_albations/`（本文件同目录）。

| 目录 | 任务 | 对应 run log |
|---|---|---|
| `seed007_static_long_stride_orig_track/` | 固定大步长 + 原有跟踪 | `2026-08-10_01-43-58_seed007_gpu0_4096` |
| `seed007_a_cmdweighted/` | 固定大步长 + cmd-weighted(Method C) | `2026-08-10_01-47-06_seed007a_gpu3_4096` |
| `seed007_b_split_xy/` | 固定大步长 + 拆分 x/y(Method C) | `2026-08-10_01-49-21_seed007b_gpu4_4096` |
| `seed008_adaptive_gait_orig_track/` | 命令自适应步频 + 原有跟踪 | `2026-08-10_01-51-31_seed008_gpu7_4096` |
| `seed008_a_cmdweighted/` | 命令自适应步频 + cmd-weighted(Method C) | `2026-08-10_01-53-46_seed008a_gpu6_4096` |
| `seed008_b_split_xy/` | 命令自适应步频 + 拆分 x/y(Method C) | `2026-08-10_01-59-44_seed008b_gpu4_4096` |

## 具体 checkpoint 路径

```
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed007_static_long_stride_orig_track\model_6000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed007_static_long_stride_orig_track\model_10000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed007_a_cmdweighted\model_7000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed007_b_split_xy\model_5000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed008_adaptive_gait_orig_track\model_10000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed008_a_cmdweighted\model_8000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed008_a_cmdweighted\model_10000.pt
D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_isaaclab\checkpoints\8_10_albations\seed008_b_split_xy\model_6000.pt
```

## 文件清单（8 个，共 ~204 MB）

| 文件 | 大小 (B) | md5 |
|---|---|---|
| seed007_static_long_stride_orig_track/model_6000.pt | 25,582,754 | 383f6d86392ce1690828ffb81739de89 |
| seed007_static_long_stride_orig_track/model_10000.pt | 25,582,858 | b237f3c6ce04caf2f278915282957ac7 |
| seed007_a_cmdweighted/model_7000.pt | 25,582,754 | 2064977d01ac8ffb3a290392986c8332 |
| seed007_b_split_xy/model_5000.pt | 25,582,754 | 5c87c0a995eb4f4af386853d344b7ccb |
| seed008_adaptive_gait_orig_track/model_10000.pt | 25,582,858 | 5775fa0f8758bbc97520d094b083db31 |
| seed008_a_cmdweighted/model_8000.pt | 25,582,754 | 3b41f5b13abf1f11bbbaaace18b2205a |
| seed008_a_cmdweighted/model_10000.pt | 25,582,858 | e00ce2db65e8d90950ec7ed444abbddf |
| seed008_b_split_xy/model_6000.pt | 25,582,690 | 804c201eb1b2a5e632c06a324e6230f2 |

## 说明

- 各 seed 对应服务器 run log：`/data0/phh/magicbot_amp_isaaclab/logs/walk_z1_omni_run_<task>/<run_log>/`
- 训练命令：`CUDA_VISIBLE_DEVICES=<gpu> ... --num_envs=4096 --device cuda:0 --run_name=<run>`
- 这些为「中途」checkpoint（非 best-by-reward），用于初步 sim2sim 验证；训练结束后建议按
  reward 拉回 best 模型 + 视频配对。
