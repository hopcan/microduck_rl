"""Torch-free choreography player shared by training, MuJoCo rehearsal, and real-robot deployment.

Defines dance routines in terms of BPM, beats, and 6-D body + 4-D head pose keyframes:
  - body_pose (6): [dx, dy, dz, roll, pitch, yaw]  (m, rad; deltas from nominal standing pose)
  - head_pose (4): [neck_pitch, head_pitch, head_yaw, head_roll]  (rad; deltas from HOME)

Deliberately free of torch / mjlab imports so `scripts/infer_policy.py` and the real robot's
50 Hz control loop can import and run the exact same interpolation curve as training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Conservative amplitude limits tuned for flat-sole, all-plastic-gear XL330 hardware
# (MICRODUCK_PLASTIC_GEARS=1): keeps CoM inside the double-support polygon and avoids
# knee/hip torque saturation.
DANCE_BODY_LIMITS: tuple[tuple[float, float], ...] = (
    (-0.015, 0.015),                    # dx [m]
    (-0.015, 0.015),                    # dy [m]
    (-0.040, 0.005),                    # dz [m] (crouch up to 4.0 cm)
    (-math.radians(12.0), math.radians(12.0)),  # roll [rad]
    (-math.radians(8.0), math.radians(10.0)),   # pitch [rad]
    (-math.radians(10.0), math.radians(10.0)),  # yaw [rad]
)

DANCE_HEAD_LIMITS: tuple[tuple[float, float], ...] = (
    (-0.35, 0.35),  # neck_pitch [rad]
    (-0.45, 0.45),  # head_pitch [rad]
    (-1.00, 1.00),  # head_yaw [rad]
    (-0.40, 0.40),  # head_roll [rad]
)

BODY_DIM = 6
HEAD_DIM = 4
ZERO_BODY: tuple[float, ...] = (0.0,) * BODY_DIM
ZERO_HEAD: tuple[float, ...] = (0.0,) * HEAD_DIM


@dataclass(frozen=True)
class DanceKeyframe:
    """One beat-timed choreography pose."""

    beats: float
    body: tuple[float, float, float, float, float, float]
    head: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if self.beats <= 0.0:
            raise ValueError(f"Keyframe beats must be > 0, got {self.beats}")
        if len(self.body) != BODY_DIM:
            raise ValueError(f"Keyframe body must have {BODY_DIM} dims, got {len(self.body)}")
        if len(self.head) != HEAD_DIM:
            raise ValueError(f"Keyframe head must have {HEAD_DIM} dims, got {len(self.head)}")


@dataclass(frozen=True)
class DanceRoutine:
    """A complete rhythm- and keyframe-defined dance routine."""

    name: str
    bpm: float
    interp_beats: float
    keyframes: tuple[DanceKeyframe, ...]
    loop: bool = True

    def __post_init__(self) -> None:
        if self.bpm <= 0.0:
            raise ValueError(f"Routine bpm must be > 0, got {self.bpm}")
        if self.interp_beats < 0.0:
            raise ValueError(f"Routine interp_beats must be >= 0, got {self.interp_beats}")
        if len(self.keyframes) < 1:
            raise ValueError("Routine must have at least one keyframe")

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def interp_s(self) -> float:
        return self.interp_beats * self.beat_s

    @property
    def total_duration_s(self) -> float:
        return sum(kf.beats for kf in self.keyframes) * self.beat_s

    def body_keyframes_s(self) -> tuple[tuple[float, tuple[float, ...]], ...]:
        """Convert to (duration_s, body_pose_6d) pairs for SequencePoseCommandCfg."""
        b = self.beat_s
        return tuple((kf.beats * b, tuple(kf.body)) for kf in self.keyframes)

    def head_keyframes_s(self) -> tuple[tuple[float, tuple[float, ...]], ...]:
        """Convert to (duration_s, head_pose_4d) pairs for SequencePoseCommandCfg."""
        b = self.beat_s
        return tuple((kf.beats * b, tuple(kf.head)) for kf in self.keyframes)


def clamp_pose(
    pose: tuple[float, ...],
    limits: tuple[tuple[float, float], ...],
) -> tuple[float, ...]:
    """Clamp each pose dimension to its safe hardware envelope."""
    return tuple(
        min(max(v, lo), hi)
        for v, (lo, hi) in zip(pose, limits, strict=True)
    )


def sample_sequence_scalar(
    t_s: float,
    keyframes_s: tuple[tuple[float, tuple[float, ...]], ...],
    interp_s: float,
    loop: bool = True,
) -> tuple[float, ...]:
    """Sample a pose sequence at time `t_s` seconds.

    Matches `mdp.SequencePoseCommand._sample` identically: each keyframe is held for
    its duration and linearly blended into the next keyframe over the last `interp_s`
    seconds (capped at half the keyframe duration).
    """
    k = len(keyframes_s)
    durs = [kf[0] for kf in keyframes_s]
    total_dur = sum(durs)
    if total_dur <= 0.0:
        return keyframes_s[0][1]

    if loop:
        t = math.fmod(t_s, total_dur)
        if t < 0.0:
            t += total_dur
    else:
        t = min(max(t_s, 0.0), total_dur - 1e-6)

    # Locate active keyframe index (equivalent to torch.searchsorted(starts, t, right=True) - 1)
    acc = 0.0
    idx = k - 1
    start = 0.0
    for i, dur in enumerate(durs):
        if t < acc + dur:
            idx = i
            start = acc
            break
        acc += dur
    else:
        start = total_dur - durs[-1]

    dur = max(durs[idx], 1e-6)
    u = (t - start) / dur
    blend = min(max(interp_s / dur, 0.0), 1.0)
    if blend <= 1e-6:
        alpha = 0.0
    else:
        alpha = min(max((u - (1.0 - blend)) / blend, 0.0), 1.0)

    next_idx = (idx + 1) % k if loop else min(idx + 1, k - 1)
    p_cur = keyframes_s[idx][1]
    p_next = keyframes_s[next_idx][1]
    return tuple((1.0 - alpha) * c + alpha * n for c, n in zip(p_cur, p_next, strict=True))


class ChoreographyPlayer:
    """50 Hz (or arbitrary-dt) player for a DanceRoutine.

    Supports runtime BPM override, amplitude scaling, startup stand-still delay,
    and linear fade-in so hardware transitions smoothly from standing into dancing.
    """

    def __init__(
        self,
        routine: DanceRoutine,
        *,
        bpm_override: float | None = None,
        amp_scale: float = 1.0,
        start_delay_s: float = 0.0,
        fade_in_s: float = 0.0,
        clamp_to_limits: bool = True,
    ) -> None:
        if bpm_override is not None and bpm_override <= 0.0:
            raise ValueError(f"bpm_override must be > 0, got {bpm_override}")
        if amp_scale < 0.0:
            raise ValueError(f"amp_scale must be >= 0, got {amp_scale}")
        self.routine = routine
        self.bpm = float(bpm_override) if bpm_override is not None else routine.bpm
        self.speed_ratio = self.bpm / routine.bpm
        self.amp_scale = float(amp_scale)
        self.start_delay_s = max(0.0, float(start_delay_s))
        self.fade_in_s = max(0.0, float(fade_in_s))
        self.clamp_to_limits = clamp_to_limits
        self._body_kfs = routine.body_keyframes_s()
        self._head_kfs = routine.head_keyframes_s()
        self._interp_s = routine.interp_s

    def sample_raw(self, t_s: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Sample unscaled, un-delayed routine poses at `t_s` (exact parity with training)."""
        t_eff = t_s * self.speed_ratio
        body = sample_sequence_scalar(t_eff, self._body_kfs, self._interp_s, loop=self.routine.loop)
        head = sample_sequence_scalar(t_eff, self._head_kfs, self._interp_s, loop=self.routine.loop)
        return body, head

    def sample(self, t_s: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Sample deployment-ready (body_pose_6d, head_pose_4d) at wall-clock `t_s`."""
        elapsed = t_s - self.start_delay_s
        if elapsed < 0.0:
            return ZERO_BODY, ZERO_HEAD

        body, head = self.sample_raw(elapsed)
        gain = self.amp_scale
        if self.fade_in_s > 0.0 and elapsed < self.fade_in_s:
            gain *= elapsed / self.fade_in_s

        body = tuple(v * gain for v in body)
        head = tuple(v * gain for v in head)
        if self.clamp_to_limits:
            body = clamp_pose(body, DANCE_BODY_LIMITS)
            head = clamp_pose(head, DANCE_HEAD_LIMITS)
        return body, head


# ---------------------------------------------------------------------------
# Built-in dance routines (all keyframes stay strictly inside hardware limits)
# ---------------------------------------------------------------------------

_R10 = math.radians(10.0)
_R8 = math.radians(8.0)
_R6 = math.radians(6.0)

# Default 16-beat (8.0 s @ 120 BPM) double-feet-planted groove:
#   Beats  1-4 : Vertical bounce + head yaw/roll groove
#   Beats  5-8 : Left/right roll sway with beat dip + counter-head sway
#   Beats  9-12: Forward/back pitch nod + synchronized neck/head nod
#   Beats 13-16: Combined bounce + smooth return to neutral
GROOVE_V1 = DanceRoutine(
    name="groove_v1",
    bpm=120.0,
    interp_beats=0.35,
    keyframes=(
        # Beats 1-4: Bounce
        DanceKeyframe(1.0, (0.0, 0.0, -0.035, 0.0, 0.0, 0.0), (0.05, -0.05,  0.65,  0.22)),
        DanceKeyframe(1.0, (0.0, 0.0,  0.000, 0.0, 0.0, 0.0), (-0.05, 0.05, -0.65, -0.22)),
        DanceKeyframe(1.0, (0.0, 0.0, -0.035, 0.0, 0.0, 0.0), (0.05, -0.05,  0.65,  0.22)),
        DanceKeyframe(1.0, (0.0, 0.0,  0.000, 0.0, 0.0, 0.0), (0.00,  0.00,  0.00,  0.00)),
        # Beats 5-8: Left / right roll sway
        DanceKeyframe(1.0, (0.0,  0.008, -0.025,  _R10, 0.0,  _R6), (0.0, 0.0,  0.50, -0.30)),
        DanceKeyframe(1.0, (0.0,  0.000,  0.000,  0.0,  0.0,  0.0), (0.0, 0.0,  0.00,  0.00)),
        DanceKeyframe(1.0, (0.0, -0.008, -0.025, -_R10, 0.0, -_R6), (0.0, 0.0, -0.50,  0.30)),
        DanceKeyframe(1.0, (0.0,  0.000,  0.000,  0.0,  0.0,  0.0), (0.0, 0.0,  0.00,  0.00)),
        # Beats 9-12: Pitch nod + neck/head nod
        DanceKeyframe(1.0, (0.0, 0.0, -0.030, 0.0,  _R8, 0.0), ( 0.25, -0.25,  0.30, 0.0)),
        DanceKeyframe(1.0, (0.0, 0.0,  0.000, 0.0, -_R6, 0.0), (-0.20,  0.25, -0.30, 0.0)),
        DanceKeyframe(1.0, (0.0, 0.0, -0.030, 0.0,  _R8, 0.0), ( 0.25, -0.25,  0.30, 0.0)),
        DanceKeyframe(1.0, (0.0, 0.0,  0.000, 0.0,  0.0, 0.0), ( 0.00,  0.00,  0.00, 0.0)),
        # Beats 13-16: Combined groove & clean resolve
        DanceKeyframe(1.0, (0.0,  0.006, -0.035,  _R8,  0.0,  0.0), (0.10, -0.10,  0.80,  0.28)),
        DanceKeyframe(1.0, (0.0, -0.006, -0.035, -_R8,  0.0,  0.0), (0.10, -0.10, -0.80, -0.28)),
        DanceKeyframe(1.0, (0.0,  0.000, -0.020,  0.0,  _R6,  0.0), (0.15, -0.15,  0.00,  0.00)),
        DanceKeyframe(1.0, (0.0,  0.000,  0.000,  0.0,  0.0,  0.0), (0.00,  0.00,  0.00,  0.00)),
    ),
    loop=True,
)

# Snappy vertical bounce + head shake (150 BPM = 0.4 s/beat)
BOUNCE_V1 = DanceRoutine(
    name="bounce_v1",
    bpm=150.0,
    interp_beats=0.375,
    keyframes=(
        DanceKeyframe(1.0, (0.0, 0.0, -0.035, 0.0, 0.0, 0.0), (0.0, 0.0,  0.85,  0.30)),
        DanceKeyframe(1.0, (0.0, 0.0,  0.000, 0.0, 0.0, 0.0), (0.0, 0.0, -0.85, -0.30)),
        DanceKeyframe(1.0, (0.0, 0.0, -0.035, 0.0, 0.0, 0.0), (0.0, 0.0,  0.85,  0.30)),
        DanceKeyframe(1.0, (0.0, 0.0,  0.000, 0.0, 0.0, 0.0), (0.0, 0.0,  0.00,  0.00)),
    ),
    loop=True,
)

# Relaxed side-to-side sway (100 BPM = 0.6 s/beat)
SWAY_V1 = DanceRoutine(
    name="sway_v1",
    bpm=100.0,
    interp_beats=0.45,
    keyframes=(
        DanceKeyframe(1.0, (0.0,  0.010, -0.020,  _R10, 0.0,  _R6), (0.0, 0.0,  0.55, -0.32)),
        DanceKeyframe(1.0, (0.0,  0.000,  0.000,  0.0,  0.0,  0.0), (0.0, 0.0,  0.00,  0.00)),
        DanceKeyframe(1.0, (0.0, -0.010, -0.020, -_R10, 0.0, -_R6), (0.0, 0.0, -0.55,  0.32)),
        DanceKeyframe(1.0, (0.0,  0.000,  0.000,  0.0,  0.0,  0.0), (0.0, 0.0,  0.00,  0.00)),
    ),
    loop=True,
)

# Clean, continuous Left <-> Right full-body sway (112 BPM, 2-beat symmetric loop):
# head turns/tilts to each side while the body leans & twists smoothly along with it,
# with no intermediate wobble beats.
_R9 = math.radians(9.0)
_R6 = math.radians(6.0)
_R4 = math.radians(4.0)

DJ_SLOW_V1 = DanceRoutine(
    name="dj_slow_v1",
    bpm=112.0,
    interp_beats=0.85,
    keyframes=(
        # Beat 1: Left (head + body smoothly lean & turn left together)
        DanceKeyframe(1.0, (0.0,  0.008, -0.024,  _R9, _R4,  _R6), (0.10, -0.10,  0.70,  0.25)),
        # Beat 2: Right (head + body smoothly lean & turn right together)
        DanceKeyframe(1.0, (0.0, -0.008, -0.024, -_R9, _R4, -_R6), (0.10, -0.10, -0.70, -0.25)),
    ),
    loop=True,
)

ROUTINES: dict[str, DanceRoutine] = {
    r.name: r for r in (GROOVE_V1, BOUNCE_V1, SWAY_V1, DJ_SLOW_V1)
}


def get_routine(name: str) -> DanceRoutine:
    """Look up a built-in routine by name."""
    if name not in ROUTINES:
        avail = ", ".join(sorted(ROUTINES))
        raise KeyError(f"Unknown dance routine {name!r}; available: {avail}")
    return ROUTINES[name]
