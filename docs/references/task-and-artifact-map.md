# 任务与产物对照

当前默认注册任务只保留三条 baseline：

| task | robot | cfg | training dir | AMP expert |
| --- | --- | --- | --- | --- |
| `walk_z1_omni_run` | Z1 23-DoF | `walk_z1_omni_run_cfg.py` + `walk_cfg.py` | `logs/walk_z1_omni_run/<run>/` | `datasets/motion_amp_expert/z1_omni_run_seed1/*.txt` |
| `z2_walk` | Z2 31-DoF | `z2_walk_cfg.py` | `logs/z2_walk/<run>/` | `datasets/motion_amp_expert/z2/*.txt` |
| `xs_run` | XS 15-DoF | `xs_run_cfg.py` + `assets/dreame_lite/xs.py` | `logs/xs_run/<run>/` | `datasets/motion_amp_expert/xs_run/*.txt` |

## Z1 seed 产物

| local path | meaning |
| --- | --- |
| `checkpoints/walk_z1_omni_run_seed003_idle20_prior23/` | Z1 seed003 best checkpoint + config snapshot |
| `checkpoints/walk_z1_omni_run_seed004_omni_gravel/` | Z1 seed004 gravel checkpoint snapshot |
| `checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/` | Z1 seed005 gravel/velocity-error checkpoint snapshot |

## checkpoint 和 policy

| type | content | use |
| --- | --- | --- |
| `model_*.pt` | actor/critic/optimizer/discriminator/AMP normalizer/iter | resume training and export |
| `exported/policy.pt` | TorchScript actor + normalizer | local/deploy inference |
| `exported/policy.onnx` | ONNX policy | external deploy / inspection |
