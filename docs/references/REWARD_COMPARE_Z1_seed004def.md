# Z1 Seed004d / 004e / 004f / 004g — Reward & Config Delta

Compares the four `seed004*` Z1 omni-run configs. All share the same PPO/AMP stack and inherit a
common lineage; **e, f, and g are one-step forks of d**. e and f each spend one "delta axis"
(push vs. stance); **g is the union of e and f** — all four deltas at once.

## Lineage

```
Seed003 (Idle20 Prior23)                 # base: gravel terrain, 4096 envs, AMPPPO 12/3/3
  └─ seed004d  (inherit_c, +terrain, better vx)   <- base of this comparison
       ├─ seed004e  (+better vy + push)
       ├─ seed004f  (+better vy + feet stance constraint)
       └─ seed004g  (+better vy + push + feet stance)   = e ∪ f
```

- d defines the full reward set, scene, and PPO hyperparams.
- e, f, g each subclass d and override only reward + `commands` (+ `__post_init__` push in e and g).

## One-line intent

| seed | what it adds over d |
|------|---------------------|
| **004d** | base — seed004c-style gravel terrain + stronger `vx` tracking (`-1.5`) |
| **004e** | stronger `vy` tracking (`-3.0`) + wider `vy` cmd (`±1.0`) + **more-frequent / stronger push** |
| **004f** | stronger `vy` tracking (`-3.0`) + wider `vy` cmd (`±1.0`) + **stand-still feet-stance** shaping |
| **004g** | **e ∪ f** — stronger `vy` (`-3.0`) + wider `vy` cmd (`±1.0`) + stronger push **and** feet-stance terms |

## Reward-term deltas (weights)

Only the terms that change are listed; all other reward terms are inherited unchanged from d.

| reward term | 004d | 004e | 004f | 004g |
|-------------|------|------|------|------|
| `lin_vel_x_cmd_error_l2` | **-1.5** | -1.5 | -1.5 | -1.5 |
| `lin_vel_y_cmd_error_l2` | **-2.5** | **-3.0** | **-3.0** | **-3.0** |
| `gait_feet_contact_number` | 2.5 | 2.5 | 2.5 | 2.5 |
| `feet_air_time` | 1.0 | 1.0 | 1.0 | 1.0 |
| `feet_height_from_ground` | 0.35 | 0.35 | 0.35 | 0.35 |
| `feet_x_distance` | — | — | **-1.0** (cmd `‖v‖<0.05`) | **-1.0** (cmd `‖v‖<0.05`) |
| `feet_y_distance` | — | — | **-1.0** (cmd `‖vy‖<0.1`) | **-1.0** (cmd `‖vy‖<0.1`) |

- `lin_vel_y_cmd_error_l2`: d `-2.5` → e/f/g `-3.0` (same `max_abs_error=2.0`).
- The two `feet_*_distance` terms (in **f** and **g**) are command-gated to near-zero commands, so
  they only shape the *standing* foot pose (fore-aft offset + lateral spacing) and never touch the gait.

The same deltas are mirrored in each env's `reward_weight_curriculum_targets` dict (e adds vy `-3.0`;
f adds vy `-3.0` + the two `feet_*_distance` `-1.0`; **g = e ∪ f** → vy `-3.0` + both `feet_*_distance` `-1.0`).

## Command ranges (`CommandsCfg`)

e, f, and g redefine `commands` **identically** (all widen lateral range vs. the inherited Seed003 base):

| field | Seed003 base (d inherits) | 004e / 004f / 004g |
|-------|--------------------------|-------------|
| `lin_vel_x` | (-1.0, 3.0) | (-1.0, 3.0) |
| `lin_vel_y` | **(-0.5, 0.5)** | **(-1.0, 1.0)** |
| `ang_vel_z` | (-1.5, 1.5) | (-1.5, 1.5) |
| `heading` | (-π, π) | (-π, π) |
| `resampling_time_range` | (6.0, 10.0) | (6.0, 10.0) |
| `rel_standing_envs` | 0.20 | 0.20 |
| `rel_turn_in_place_envs` | — | 0.12 |
| `rel_heading_envs` | — | 0.0 |
| `heading_command` | — | False |
| `enable_lin_vel_x_curriculum` | — | False |

e, f, and g are byte-identical on the command block.

## Domain randomization (push) — all four inherit push; e and g tighten it

A `push_robot` event is defined once in the base `DreameWalkFlatEnvCfg`
(`walk_cfg.py:579-583`) and inherited by the whole chain — so **d, e, f, and g all push**.
Nothing in Seed003 / `DreameZ1OmniRunFlatEnvCfg` / seed004d overrides or removes it.

| push param | base (d & f inherit) | 004e / 004g override |
|---|---|---|
| `interval_range_s` | **(10.0, 15.0)** | **(6.0, 10.0)** ← more frequent |
| `velocity_range.x` | (-1.0, 1.0) | (-1.0, 1.0) |
| `velocity_range.y` | **(-1.0, 1.0)** | **(-1.5, 1.5)** ← stronger lateral |

- **d** and **f**: keep the base push unchanged (interval 10–15 s, y∈±1.0).
- **e** and **g**: `__post_init__` reassigns `self.domain_rand.events.push_robot` — same function,
  but a **shorter interval** (pushes ~every 6–10 s instead of 10–15 s) **and a wider lateral
  magnitude** (y ±1.0 → ±1.5). Neither adds push; they make the inherited push harder/more often.
- **f** has no `__post_init__` — its delta budget goes to stance shaping, push stays at base.

## Agent / PPO config

Identical across all four except the project/experiment name strings. Inherited from d:
`seed=4`, `num_steps_per_env=12`, `max_iterations=15000`, AMPPPO `num_learning_epochs=3`,
`num_mini_batches=3`, `lr=1e-3` (adaptive), `entropy_coef=0.005`, symmetry on (data-aug + mirror loss 1.0).
Motion clips and `amp_motion_mirror=True` are inherited from d unchanged.

## Essence

- **d → e**: "make it track lateral velocity harder **and** survive harder/more-frequent shoves" (vy `-3.0`, vy cmd `±1.0`, push interval 10–15→6–10 s, y ±1.0→±1.5).
- **d → f**: "make it track lateral velocity harder **and** stand cleanly" (vy `-3.0`, vy cmd `±1.0`, + stance feet terms; push stays at base).
- **d → g**: "do both at once" — vy `-3.0`, vy cmd `±1.0`, push interval 10–15→6–10 s / y ±1.0→±1.5, **and** stance feet terms. g = e ∪ f (four deltas vs d).
- **e vs f vs g**: same vy upgrades; **e = stronger push / no stance**, **f = +stance / base push**, **g = stronger push + stance**. Pick e for push robustness, f for a tidy stand, g to train both stresses jointly.

### seed004g — the four deltas vs seed004d (explicit)

1. `lin_vel_y_cmd_error_l2` weight `-2.5 → -3.0`
2. `lin_vel_y` command range `(-0.5, 0.5) → (-1.0, 1.0)`
3. `push_robot` interval `(10, 15) s → (6, 10) s` and lateral `y (-1.0, 1.0) → (-1.5, 1.5)`
4. new `feet_x_distance` + `feet_y_distance` terms at `-1.0` each (command-gated, standing-only)

Opt-in task id: `walk_z1_omni_run_seed004g_inherit_d_better_vy_push_and_feet_stance`:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004g_inherit_d_better_vy_push_and_feet_stance.register \
  --task=walk_z1_omni_run_seed004g_inherit_d_better_vy_push_and_feet_stance \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:0
```
