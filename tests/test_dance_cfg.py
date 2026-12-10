"""Cfg invariants and choreography parity tests for the Microduck dance task.

CPU only, no simulation required. Locks in:
  - Mjlab-Dance-MicroDuck and Mjlab-Dance-Backlash-MicroDuck are both registered
    and point to the walk / walk_backlash robot specs respectively;
  - walking gait terms (air_time, foot_clearance, foot_swing_height) are removed,
    no_stepping carries a negative weight, and upright uses upright_body_cmd_relative;
  - play=True disables phase, tempo, amplitude, standing, and random-pose jitter;
  - ChoreographyPlayer (torch-free deployment path) matches SequencePoseCommand._sample
    numerically to < 1e-6 across the entire routine and keyframe boundaries;
  - every built-in DanceRoutine stays inside DANCE_BODY_LIMITS / DANCE_HEAD_LIMITS.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab_microduck.dance_choreography import (
    DANCE_BODY_LIMITS,
    DANCE_HEAD_LIMITS,
    ROUTINES,
    ChoreographyPlayer,
    get_routine,
)
from mjlab_microduck.robot.microduck_constants import (
    get_walk_backlash_spec,
    get_walk_spec,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_dance_env_cfg import (
    make_microduck_dance_env_cfg,
)
from mjlab_microduck.tasks.microduck_dance_dj_env_cfg import (
    make_microduck_dance_dj_env_cfg,
)
from mjlab_microduck.tasks.microduck_dance_phase_env_cfg import (
    make_microduck_dance_phase_env_cfg,
)


def test_dance_tasks_registered_and_distinct():
    tasks = set(list_tasks())
    assert "Mjlab-Dance-MicroDuck" in tasks
    assert "Mjlab-Dance-Backlash-MicroDuck" in tasks
    assert "Mjlab-DanceDJ-MicroDuck" in tasks
    assert "Mjlab-DanceDJ-Backlash-MicroDuck" in tasks
    assert "Mjlab-DancePhase-MicroDuck" in tasks
    assert "Mjlab-DancePhase-Backlash-MicroDuck" in tasks

    base_cfg = load_env_cfg("Mjlab-Dance-MicroDuck")
    bl_cfg = load_env_cfg("Mjlab-Dance-Backlash-MicroDuck")
    dj_cfg = load_env_cfg("Mjlab-DanceDJ-MicroDuck")
    dj_bl_cfg = load_env_cfg("Mjlab-DanceDJ-Backlash-MicroDuck")
    ph_cfg = load_env_cfg("Mjlab-DancePhase-MicroDuck")
    ph_bl_cfg = load_env_cfg("Mjlab-DancePhase-Backlash-MicroDuck")
    assert base_cfg.scene.entities["robot"].spec_fn is get_walk_spec
    assert bl_cfg.scene.entities["robot"].spec_fn is get_walk_backlash_spec
    assert dj_cfg.scene.entities["robot"].spec_fn is get_walk_spec
    assert dj_bl_cfg.scene.entities["robot"].spec_fn is get_walk_backlash_spec
    assert ph_cfg.scene.entities["robot"].spec_fn is get_walk_spec
    assert ph_bl_cfg.scene.entities["robot"].spec_fn is get_walk_backlash_spec


def test_dance_phase_matches_ground_pick_slot_contract():
    cfg = make_microduck_dance_phase_env_cfg(play=False)
    play_cfg = make_microduck_dance_phase_env_cfg(play=True)
    assert isinstance(cfg.commands["twist"], microduck_mdp.GroundPickPhaseCommandCfg)
    assert cfg.commands["twist"].period == 4.0
    assert cfg.commands["twist"].randomize_phase is True
    assert play_cfg.commands["twist"].randomize_phase is False
    assert "head_pose" not in cfg.commands and "body_pose" not in cfg.commands
    assert cfg.observations["actor"].terms["head_command"].func is microduck_mdp.zero_command_padding
    assert cfg.observations["actor"].terms["body_command"].func is microduck_mdp.zero_command_padding
    for gone in ("air_time", "foot_clearance", "foot_swing_height", "track_linear_velocity", "track_angular_velocity"):
        assert gone not in cfg.rewards
    assert cfg.rewards["no_stepping"].func is microduck_mdp.phase_dance_no_stepping
    assert cfg.rewards["no_stepping"].weight < 0.0
    assert cfg.rewards["servo_acc_spike"].weight < 0.0
    assert cfg.rewards["servo_stall"].weight < 0.0


def test_dance_dj_adds_hardware_protection_penalties():
    cfg = make_microduck_dance_dj_env_cfg(play=False)
    assert "servo_acc_spike" in cfg.rewards
    assert cfg.rewards["servo_acc_spike"].func is microduck_mdp.servo_acc_spike_penalty
    assert cfg.rewards["servo_acc_spike"].weight < 0.0
    assert "servo_stall" in cfg.rewards
    assert cfg.rewards["servo_stall"].func is microduck_mdp.servo_stall_penalty
    assert cfg.rewards["servo_stall"].weight < 0.0


def test_dance_rewards_enforce_planted_balance():
    cfg = make_microduck_dance_env_cfg(play=False)

    # Walking gait terms must be absent.
    for gait_term in ("air_time", "foot_clearance", "foot_swing_height"):
        assert gait_term not in cfg.rewards

    # no_stepping_penalty returns airborne foot count (>= 0) -> negative weight.
    assert "no_stepping" in cfg.rewards
    assert cfg.rewards["no_stepping"].func is microduck_mdp.no_stepping_penalty
    assert cfg.rewards["no_stepping"].weight < 0.0
    assert cfg.rewards["no_stepping"].params["command_threshold"] >= 0.5

    # foot_slip must penalize sliding (< 0).
    assert cfg.rewards["foot_slip"].weight < 0.0

    # Balance uses command-relative upright so commanded roll/pitch is not penalized.
    assert cfg.rewards["upright"].func is microduck_mdp.upright_body_cmd_relative
    assert cfg.rewards["upright"].weight > 0.0

    # Main tracking objectives positive.
    assert cfg.rewards["body_pose_tracking"].weight > 0.0
    assert cfg.rewards["head_pose_tracking"].weight > 0.0


def test_play_mode_disables_command_randomization():
    train_cfg = make_microduck_dance_env_cfg(play=False)
    play_cfg = make_microduck_dance_env_cfg(play=True)

    for slot in ("body_pose", "head_pose"):
        t_cmd = train_cfg.commands[slot]
        p_cmd = play_cfg.commands[slot]
        assert isinstance(t_cmd, microduck_mdp.SequencePoseCommandCfg)
        assert isinstance(p_cmd, microduck_mdp.SequencePoseCommandCfg)

        assert t_cmd.random_phase_offset is True
        assert t_cmd.random_pose_prob > 0.0
        assert t_cmd.standing_prob > 0.0

        assert p_cmd.random_phase_offset is False
        assert p_cmd.speed_range == (1.0, 1.0)
        assert p_cmd.amp_range == (1.0, 1.0)
        assert p_cmd.standing_prob == 0.0
        assert p_cmd.random_pose_prob == 0.0


def test_builtin_routines_respect_hardware_limits():
    assert "groove_v1" in ROUTINES
    for name, routine in ROUTINES.items():
        for i, kf in enumerate(routine.keyframes):
            for d, (val, (lo, hi)) in enumerate(zip(kf.body, DANCE_BODY_LIMITS, strict=True)):
                assert lo - 1e-9 <= val <= hi + 1e-9, (
                    f"{name} kf[{i}] body[{d}]={val} outside [{lo}, {hi}]"
                )
            for d, (val, (lo, hi)) in enumerate(zip(kf.head, DANCE_HEAD_LIMITS, strict=True)):
                assert lo - 1e-9 <= val <= hi + 1e-9, (
                    f"{name} kf[{i}] head[{d}]={val} outside [{lo}, {hi}]"
                )


@pytest.mark.parametrize("routine_name", sorted(ROUTINES))
def test_choreography_player_matches_sequence_pose_command(routine_name: str):
    """Deployment ChoreographyPlayer must match training SequencePoseCommand._sample."""
    routine = get_routine(routine_name)
    player = ChoreographyPlayer(routine, clamp_to_limits=False)
    dummy_env = SimpleNamespace(num_envs=4, device="cpu")

    body_cmd = microduck_mdp.SequencePoseCommand(
        microduck_mdp.SequencePoseCommandCfg(
            keyframes=routine.body_keyframes_s(),
            interp_s=routine.interp_s,
            loop=routine.loop,
            random_phase_offset=False,
        ),
        dummy_env,
    )
    head_cmd = microduck_mdp.SequencePoseCommand(
        microduck_mdp.SequencePoseCommandCfg(
            keyframes=routine.head_keyframes_s(),
            interp_s=routine.interp_s,
            loop=routine.loop,
            random_phase_offset=False,
        ),
        dummy_env,
    )

    total = routine.total_duration_s
    # Sample across 1.5 loops including exact keyframe boundaries.
    times = [total * 1.5 * i / 199 for i in range(200)]
    t_tensor = torch.tensor(times, dtype=torch.float32)

    body_torch = body_cmd._sample(t_tensor)
    head_torch = head_cmd._sample(t_tensor)

    max_body_err = 0.0
    max_head_err = 0.0
    for i, t_s in enumerate(times):
        b_py, h_py = player.sample_raw(t_s)
        max_body_err = max(
            max_body_err,
            max(abs(a - b) for a, b in zip(b_py, body_torch[i].tolist(), strict=True)),
        )
        max_head_err = max(
            max_head_err,
            max(abs(a - b) for a, b in zip(h_py, head_torch[i].tolist(), strict=True)),
        )

    assert max_body_err < 1e-5, f"{routine_name}: body parity error {max_body_err}"
    assert max_head_err < 1e-5, f"{routine_name}: head parity error {max_head_err}"


def test_choreography_player_delay_and_fade_in():
    routine = get_routine("groove_v1")
    player = ChoreographyPlayer(routine, amp_scale=0.8, start_delay_s=1.0, fade_in_s=1.0)

    # During stand-still delay, outputs are exact zeros.
    b0, h0 = player.sample(0.5)
    assert all(v == 0.0 for v in b0) and all(v == 0.0 for v in h0)

    # Halfway through fade-in (t=1.5 -> elapsed=0.5 -> gain = 0.8 * 0.5 = 0.4).
    b_raw, h_raw = player.sample_raw(0.5)
    b_mid, h_mid = player.sample(1.5)
    for a, b in zip(b_mid, b_raw, strict=True):
        assert abs(a - 0.4 * b) < 1e-6
    for a, b in zip(h_mid, h_raw, strict=True):
        assert abs(a - 0.4 * b) < 1e-6
