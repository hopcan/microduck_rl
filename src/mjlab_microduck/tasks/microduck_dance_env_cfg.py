"""Microduck DANCE task — double-feet-planted choreography tracking & balance.

Architecture:
  - Keeps the unified 65-D actor observation -> 15-D action (`mouth-v1`) contract so
    the exported ONNX is hot-swappable with the rest of the microduck policy family.
  - A torch-free 50 Hz choreography player (`mjlab_microduck.dance_choreography`)
    defines BPM, beats, keyframes, and interpolation in code and drives the
    `body_pose(6)` (`[dx, dy, dz, roll, pitch, yaw]`) and `head_pose(4)`
    (`[neck_pitch, head_pitch, head_yaw, head_roll]`) command slots.
  - During training, `SequencePoseCommand` mixes:
      * 60% built-in choreography (`groove_v1`) with per-episode tempo (`0.65x..1.35x`)
        and amplitude (`0.25x..1.15x`) randomization,
      * 30% smoothly-ramped random targets inside `DANCE_BODY_LIMITS` /
        `DANCE_HEAD_LIMITS`, so editing rhythm, moves, or timing in code transfers
        to hardware WITHOUT retraining,
      * 10% zero-command standing so transitions into/out of a dance stay crisp.
  - In `play=True`, all randomization is turned off so beat 0 plays in sync.

Hardware target:
  - Flat soles (`walk` robot model) + all-plastic gears (`MICRODUCK_PLASTIC_GEARS=1`
    in the training/play shell environment; `--plastic-gears` in `infer_policy.py`).
  - Both feet stay planted (`air_time` / `foot_clearance` / `foot_swing_height`
    removed, `no_stepping_penalty` active with negative weight, stronger `foot_slip`).
  - Balance uses `upright_body_cmd_relative` so strong upright stability does not
    fight commanded roll/pitch sway.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from mjlab_microduck.dance_choreography import (
    DANCE_BODY_LIMITS,
    DANCE_HEAD_LIMITS,
    GROOVE_V1,
    get_routine,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG

ENABLE_SYMMETRY = False

# Default routine used for training and play (imported from the shared torch-free module).
DEFAULT_DANCE_ROUTINE = GROOVE_V1.name
DANCE_SEQUENCE = GROOVE_V1.body_keyframes_s()
HEAD_SEQUENCE = GROOVE_V1.head_keyframes_s()
DANCE_SEQ_INTERP_S = GROOVE_V1.interp_s

# Tiny twist ranges keep the twist(3) slot alive without encouraging locomotion.
TWIST_TINY_LIN = 0.01   # m/s
TWIST_TINY_ANG = 0.02   # rad/s

# Generalization sampling during training (disabled automatically when play=True).
DANCE_SPEED_RANGE = (0.65, 1.35)
DANCE_AMP_RANGE = (0.25, 1.15)
DANCE_STANDING_PROB = 0.10
DANCE_RANDOM_POSE_PROB = 0.30
DANCE_RANDOM_PERIOD_S = (0.35, 0.90)

# Gentle pushes keep balance robust on real hardware without overpowering mid-sway poses.
DANCE_PUSH_INTERVAL_S = (4.0, 7.0)
DANCE_PUSH_VEL_RANGE = (-0.15, 0.15)

# Relaxed leg pose regularization so squats and roll/pitch sway are not pulled back to HOME.
DANCE_STD_POSE = {
    r".*hip_yaw.*": 0.35,
    r".*hip_roll.*": 0.25,
    r".*hip_pitch.*": 0.50,
    r".*knee.*": 0.50,
    r".*ankle.*": 0.50,
}

# Empirically measured standing trunk height on the 2026-12 walk model (STAND_Z).
DANCE_NOMINAL_HEIGHT = 0.115


def make_microduck_dance_env_cfg(
    play: bool = False,
    routine_name: str = DEFAULT_DANCE_ROUTINE,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck choreography-tracking & balance environment configuration."""

    routine = get_routine(routine_name)
    cfg = make_microduck_velocity_env_cfg(play=play)

    # === Commands ===
    # Keep twist(3) near zero so the robot dances in place while keeping the slot live.
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-TWIST_TINY_LIN, TWIST_TINY_LIN)
    twist.ranges.lin_vel_y = (-TWIST_TINY_LIN, TWIST_TINY_LIN)
    twist.ranges.ang_vel_z = (-TWIST_TINY_ANG, TWIST_TINY_ANG)

    # Head and body pose sequences come from the shared DanceRoutine.
    # Training adds tempo/amplitude/random-pose generalization; play replays beat 0 deterministically.
    cfg.commands["head_pose"] = microduck_mdp.SequencePoseCommandCfg(
        keyframes=routine.head_keyframes_s(),
        interp_s=routine.interp_s,
        loop=routine.loop,
        random_phase_offset=not play,
        speed_range=(1.0, 1.0) if play else DANCE_SPEED_RANGE,
        amp_range=(1.0, 1.0) if play else DANCE_AMP_RANGE,
        standing_prob=0.0 if play else DANCE_STANDING_PROB,
        random_pose_prob=0.0 if play else DANCE_RANDOM_POSE_PROB,
        random_pose_ranges=DANCE_HEAD_LIMITS,
        random_pose_period_s=DANCE_RANDOM_PERIOD_S,
    )

    cfg.commands["body_pose"] = microduck_mdp.SequencePoseCommandCfg(
        keyframes=routine.body_keyframes_s(),
        interp_s=routine.interp_s,
        loop=routine.loop,
        random_phase_offset=not play,
        speed_range=(1.0, 1.0) if play else DANCE_SPEED_RANGE,
        amp_range=(1.0, 1.0) if play else DANCE_AMP_RANGE,
        standing_prob=0.0 if play else DANCE_STANDING_PROB,
        random_pose_prob=0.0 if play else DANCE_RANDOM_POSE_PROB,
        random_pose_ranges=DANCE_BODY_LIMITS,
        random_pose_period_s=DANCE_RANDOM_PERIOD_S,
    )

    # === Rewards ===
    # Remove walking gait terms — both feet stay planted throughout the dance.
    for name in ("air_time", "foot_clearance", "foot_swing_height"):
        cfg.rewards.pop(name, None)

    # Enforce double-feet-planted stance: no_stepping_penalty returns >= 0 airborne foot
    # count, so it MUST carry a negative weight. command_threshold=1.0 >> TWIST_TINY keeps
    # it active on every step.
    cfg.rewards["no_stepping"] = RewardTermCfg(
        func=microduck_mdp.no_stepping_penalty,
        weight=-2.0,
        params={
            "sensor_name": "feet_ground_contact",
            "command_name": "twist",
            "command_threshold": 1.0,
        },
    )

    # Stronger foot_slip prevents soles from skating sideways during roll/pitch sway.
    cfg.rewards["foot_slip"].weight = -0.5
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.0

    # Stay in place (zero-twist velocity tracking).
    cfg.rewards["track_linear_velocity"].weight = 0.5
    cfg.rewards["track_angular_velocity"].weight = 0.5

    # Strong balance relative to the COMMANDED body_pose roll/pitch so commanded sway
    # is rewarded rather than penalized by flat-ground upright.
    cfg.rewards["upright"] = RewardTermCfg(
        func=microduck_mdp.upright_body_cmd_relative,
        weight=2.0,
        params={
            "std": math.sqrt(0.05),
            "command_name": "body_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Low motion-blocking penalties so rhythmic squats and sways stay snappy.
    cfg.rewards["body_ang_vel"].weight = -0.01
    cfg.rewards["angular_momentum"].weight = -0.005

    # Relaxed leg pose regularization: choreography tracking drives the legs.
    cfg.rewards["pose"].weight = 0.15
    cfg.rewards["pose"].params["std_standing"] = DANCE_STD_POSE
    cfg.rewards["pose"].params["std_walking"] = DANCE_STD_POSE
    cfg.rewards["pose"].params["std_running"] = DANCE_STD_POSE

    # Secondary task objective: head groove tracking (wide enough std for ±1.0 rad yaw).
    cfg.rewards["head_pose_tracking"].weight = 1.5
    cfg.rewards["head_pose_tracking"].params["std"] = 0.6

    # Primary task objective: 6-D body pose choreography tracking.
    cfg.rewards["body_pose_tracking"].weight = 3.0
    cfg.rewards["body_pose_tracking"].params["nominal_height"] = DANCE_NOMINAL_HEIGHT
    cfg.rewards["body_pose_tracking"].params["xy_std"] = 0.04
    cfg.rewards["body_pose_tracking"].params["z_std"] = 0.025
    cfg.rewards["body_pose_tracking"].params["angle_std"] = math.radians(8.0)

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
    # Drop walking/uniform-range curricula that do not apply to SequencePoseCommand.
    for name in ("standing_envs", "head_pose_range", "body_pose_range"):
        cfg.curriculum.pop(name, None)

    # Smoothness curriculum: firmer cap (-0.4) protects plastic-gear servos from chatter
    # while keeping 1.5-2.5 Hz beats responsive.
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.05},
        {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.15},
        {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.25},
        {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.40},
    ]

    return cfg


MicroduckDanceRlCfg = RslRlOnPolicyRunnerCfg(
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
    experiment_name="dance",
    run_name="dance",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)
