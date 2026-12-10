"""Microduck PHASE DANCE — one-button official gamepad dance via the `ground_pick` slot.

Designed for the stock Microduck minimal system image (`pollen-robotics/microduck`
daemon `robotd`):
  - Loaded into the built-in `ground_pick` slot:
        sudo robotctl policy load ground_pick <user>/microduck-dance-phase
  - Pressing the Ground Pick button on the official gamepad runs a 4.0 s phase clock
    `twist = [cos(2πφ), sin(2πφ), 0]` (head_pose & body_pose zero-padded, mouth live).
  - Over the 4.0 s cycle, the duck smoothly ramps in from standing, performs 3 clean
    symmetric Left <-> Right head+body sway cycles with both feet planted, and ramps
    back to neutral standing for a clean hand-off to the walk/stand policy.
  - Tuned for flat soles (`walk` model) + all-plastic gears (`MICRODUCK_PLASTIC_GEARS=1`)
    with `servo_acc_spike`, `servo_stall`, and firm `action_rate_l2` protection.
"""

from __future__ import annotations

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_dance_dj_env_cfg import (
    DJ_SERVO_ACC_THRESH,
    DJ_SERVO_ACC_WEIGHT,
    DJ_SERVO_STALL_TORQUE,
    DJ_SERVO_STALL_VEL,
    DJ_SERVO_STALL_WEIGHT,
)
from mjlab_microduck.tasks.microduck_dance_env_cfg import (
    DANCE_NOMINAL_HEIGHT,
    DANCE_PUSH_INTERVAL_S,
    DANCE_PUSH_VEL_RANGE,
    DANCE_STD_POSE,
    ENABLE_SYMMETRY,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG

# Must match robotd's ground_pick slot period (4.0 s).
DANCE_PHASE_PERIOD_S = 4.0
DANCE_PHASE_CYCLES = 3.0  # 3 full Left <-> Right cycles per 4.0 s (~90-110 BPM feel)


def make_microduck_dance_phase_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create one-button gamepad phase-driven dance environment configuration."""

    cfg = make_microduck_velocity_env_cfg(play=play)

    # === Commands ===
    # Replace twist with the exact 4.0 s phase clock `robotd` drives in the ground_pick slot.
    base_twist = cfg.commands["twist"]
    base_twist.rel_standing_envs = 0.0
    base_twist.rel_heading_envs = 0.0
    valid_fields = {f.name for f in dataclasses.fields(microduck_mdp.GroundPickPhaseCommandCfg)}
    base_kwargs = {k: v for k, v in vars(base_twist).items() if k in valid_fields}
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(
        **{
            **base_kwargs,
            "class_type": microduck_mdp.GroundPickPhaseCommand,
            "period": DANCE_PHASE_PERIOD_S,
            "randomize_phase": not play,
        }
    )

    # head_pose(4) and body_pose(6) are ZERO-PADDED to match what `robotd` feeds
    # during a ground_pick skill, keeping the 65-D `mouth-v1` obs contract intact.
    cfg.commands.pop("head_pose", None)
    cfg.commands.pop("body_pose", None)
    for group in ("actor", "critic"):
        if group in cfg.observations:
            cfg.observations[group].terms["head_command"] = ObservationTermCfg(
                func=microduck_mdp.zero_command_padding,
                params={"dim": 4},
            )
            cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                func=microduck_mdp.zero_command_padding,
                params={"dim": 6},
            )

    # === Rewards ===
    # Remove walking gait, velocity-tracking, and pose-command terms that would conflict
    # with the phase clock in `twist` or zero-padded `head_pose`/`body_pose`.
    for name in (
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "track_linear_velocity",
        "track_angular_velocity",
        "head_pose_bias",
    ):
        cfg.rewards.pop(name, None)

    # Enforce double-feet-planted stance unconditionally (twist carries unit-norm phase).
    cfg.rewards["no_stepping"] = RewardTermCfg(
        func=microduck_mdp.phase_dance_no_stepping,
        weight=-2.0,
        params={"sensor_name": "feet_ground_contact"},
    )

    cfg.rewards["foot_slip"].weight = -0.5
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.0

    # Balance relative to the phase-driven target roll/pitch.
    cfg.rewards["upright"] = RewardTermCfg(
        func=microduck_mdp.phase_dance_upright,
        weight=2.0,
        params={
            "std": math.sqrt(0.05),
            "command_name": "twist",
            "cycles": DANCE_PHASE_CYCLES,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Primary & secondary phase-driven Left <-> Right sway tracking.
    cfg.rewards["body_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.phase_dance_body_tracking,
        weight=3.0,
        params={
            "command_name": "twist",
            "nominal_height": DANCE_NOMINAL_HEIGHT,
            "xy_std": 0.04,
            "z_std": 0.025,
            "angle_std": math.radians(8.0),
            "cycles": DANCE_PHASE_CYCLES,
        },
    )
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.phase_dance_head_tracking,
        weight=1.5,
        params={
            "command_name": "twist",
            "std": 0.6,
            "cycles": DANCE_PHASE_CYCLES,
        },
    )

    # Low motion blockers + relaxed leg pose reg.
    cfg.rewards["body_ang_vel"].weight = -0.01
    cfg.rewards["angular_momentum"].weight = -0.005
    cfg.rewards["pose"].weight = 0.15
    cfg.rewards["pose"].params["std_standing"] = DANCE_STD_POSE
    cfg.rewards["pose"].params["std_walking"] = DANCE_STD_POSE
    cfg.rewards["pose"].params["std_running"] = DANCE_STD_POSE

    # Plastic-gear hardware protection penalties.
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

    # === Events ===
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].interval_range_s = (
            (1.5, 2.5) if play else DANCE_PUSH_INTERVAL_S
        )
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": DANCE_PUSH_VEL_RANGE,
            "y": DANCE_PUSH_VEL_RANGE,
        }

    # === Curriculum ===
    for name in ("standing_envs", "head_pose_range", "body_pose_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(name, None)

    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.05},
        {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.18},
        {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.35},
        {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.50},
    ]

    return cfg


MicroduckDancePhaseRlCfg = RslRlOnPolicyRunnerCfg(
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
    experiment_name="dance_phase",
    run_name="dance_phase",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)
