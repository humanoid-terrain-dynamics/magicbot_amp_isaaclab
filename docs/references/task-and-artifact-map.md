# 任务与产物对照

当前默认 registry 只保留一条 baseline：

| task | robot | cfg | training dir | AMP expert |
| --- | --- | --- | --- | --- |
| `walk_z1_omni_run` | Z1 23-DoF | `walk_z1_omni_run_cfg.py` + `walk_cfg.py` | `logs/walk_z1_omni_run/<run>/` | `datasets/motion_amp_expert/z1_omni_run_seed1/*.txt` |

## Z1 checkpoint

| local path | meaning |
| --- | --- |
| `checkpoints/walk_z1_omni_run_seed003_idle20_prior23/` | Z1 seed003 reference checkpoint + config snapshot |
| `checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/` | 当前 Z1 sim2sim base checkpoint |

## checkpoint 与 policy

| type | content | use |
| --- | --- | --- |
| `model_*.pt` | actor/critic/optimizer/discriminator/AMP normalizer/iter | resume training and export |
| `exported/policy.pt` | TorchScript actor + normalizer | local/deploy inference |
| `exported/policy.onnx` | ONNX policy | external deploy / inspection |
