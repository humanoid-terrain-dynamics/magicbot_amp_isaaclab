@echo off
REM ===========================================================================
REM  Z1 sim2sim launcher (no bash "\" line-continuation gotcha, no PS exec-policy)
REM
REM  Usage (run from repo root magicbot_amp_isaaclab\):
REM    legged_lab\scripts\z1\run_sim2sim.cmd <policy.pt> [vx vy wz]
REM
REM  Optional env vars (set before calling):
REM    PROFILE   = unbounded | z2_walk   (default: unbounded)
REM    DURATION  = seconds                                    (default: 60)
REM    EXTRA     = any extra flags, e.g. "--smoke 200 --headless"  (default: none)
REM
REM  Examples:
REM    legged_lab\scripts\z1\run_sim2sim.cmd checkpoints\walk_z1_omni_run_seed004_omni_gravel\best_so_far_model_9900.pt 1.0 0.3 0.5
REM    legged_lab\scripts\z1\run_sim2sim.cmd checkpoints\walk_z1_omni_run_seed003_idle20_prior23\best_so_far_model_35700.pt 0 0 0
REM    set EXTRA=--smoke 200 --headless & legged_lab\scripts\z1\run_sim2sim.cmd checkpoints\walk_z1_omni_run_seed003_idle20_prior23\best_so_far_model_35700.pt 1.5 0 0
REM ===========================================================================
setlocal

set "POLICY=%~1"
if "%POLICY%"=="" (
  echo Usage: %~nx0 ^<policy.pt^> [vx vy wz]
  echo   e.g. %~nx0 checkpoints\walk_z1_omni_run_seed003_idle20_prior23\best_so_far_model_35700.pt 1.5 0 0
  exit /b 1
)

set "VX=%~2"
set "VY=%~3"
set "WZ=%~4"
if "%VX%"=="" set "VX=0"
if "%VY%"=="" set "VY=0"
if "%WZ%"=="" set "WZ=0"
if "%PROFILE%"=="" set "PROFILE=unbounded"
if "%DURATION%"=="" set "DURATION=60"

python legged_lab\scripts\z1\sim2sim.py --policy "%POLICY%" --command-profile %PROFILE% --command %VX% %VY% %WZ% --duration %DURATION% %EXTRA%

endlocal
