"""Microduck DJ DANCE (slow, hardware-protective) task — inspired by emwstudio/DuckEMW.

Keeps `microduck_dance_env_cfg.py` untouched and builds a dedicated task around
`DJ_SLOW_V1` (92 BPM, 24-beat structured DJ routine: intro bounce -> hip sway ->
downbeat headbang -> alternating squat/sway climax -> cooldown) with extra
plastic-gear hardware protection penalties:
  - `servo_acc_spike`: penalizes servo joint |accel| > 250 rad/s² (shock loads
    that strip plastic gear teeth via reflected rotor inertia),
  - `servo_stall`: gently penalizes high-torque / near-zero-velocity stalls
    (> 0.35 N·m at < 0.5 rad/s) to reduce thermal buildup,
  - firmer `action_rate_l2` curriculum (-0.05 -> -0.50) for silky-smooth motion.

All keyframes stay inside `DANCE_BODY_LIMITS` / `DANCE_HEAD_LIMITS`, so policies
trained on `Mjlab-Dance-MicroDuck` can also replay `dj_slow_v1` directly without
retraining, while `Mjlab-DanceDJ-MicroDuck` produces an even gentler policy for
long plastic-gear hardware runs.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from mjlab_microduck.dance_choreography import DJ_SLOW_V1
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_dance_env_cfg import (
    ENABLE_SYMMETRY,
    make_microduck_dance_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import NUM_STEPS_PER_ENV
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG

# Hardware protection thresholds tuned for all-plastic-gear XL330 servos.
DJ_SERVO_ACC_THRESH = 250.0     # rad/s²
DJ_SERVO_ACC_WEIGHT = -1.0e-3   # negative: servo_acc_spike_penalty returns >= 0
DJ_SERVO_STALL_TORQUE = 0.35    # N·m
DJ_SERVO_STALL_VEL = 0.5        # rad/s
DJ_SERVO_STALL_WEIGHT = -0.03   # negative & light so slow squats stay smooth, not ballistic


def make_microduck_dance_dj_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the slow, hardware-protective DJ dance environment configuration."""
    cfg = make_microduck_dance_env_cfg(play=play, routine_name=DJ_SLOW_V1.name)

    # Slower tempo randomization centered around 92 BPM (approx. 65-115 BPM)
    if not play:
        for slot in ("body_pose", "head_pose"):
            cfg.commands[slot].speed_range = (0.70, 1.25)
            cfg.commands[slot].random_pose_period_s = (0.50, 1.10)

    # Hardware-protection penalties (both return >= 0 -> negative weights).
    cfg.rewards["servo_acc_spike"] = RewardTermCfg(
        func=microduck_mdp.servo_acc_spike_penalty,
        weight=DJ_SERVO_ACC_WEIGHT,
        params={"acc_thresh": DJ_SERVO_ACC_THRESH},
    )
    cfg.rewards["servo_stall"] = RewardTermCfg(
        func=microduck_mdp.servo_stall_penalty,
        weight=DJ_SERVO_STALL_WEIGHT,
        params={
            "torque_thresh": DJ_SERVO_STALL_TORQUE,
            "vel_thresh": DJ_SERVO_STALL_VEL,
        },
    )

    # Slightly firmer smoothness cap (-0.50) to keep plastic gears quiet and cool.
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.05},
        {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.18},
        {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.35},
        {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.50},
    ]

    return cfg


MicroduckDanceDjRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="dance_dj",
    run_name="dance_dj",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)
