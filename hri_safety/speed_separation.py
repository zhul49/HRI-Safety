"""Speed-and-separation safety layer for a robot arm near a person.

The layer sits between a controller and the robot. Every control step the
controller proposes the next joint command; the layer measures the gap between
the robot and the person and passes the step, shrinks it, or drops it::

    gap >= slow_gap               the step passes unchanged
    stop_gap < gap < slow_gap     the step is scaled down, linearly to zero
    gap <= stop_gap               the step is dropped: the robot holds

Only a step that brings the robot closer to the person is limited. A step that
keeps or widens the gap always passes, so the controller can back away.

A person who is closing in gets more room: their fastest recent closing speed
times ``reaction_s`` is added to both thresholds, so the robot stops earlier
for a fast hand than for a still one.

The layer only ever shortens the controller's step. It can slow or stop an
approach, but it cannot retreat: a person who reaches a robot that is already
holding still will touch it.

Nothing here depends on a simulator. ``gap`` is any function that returns the
signed distance in metres between the robot at joint configuration ``q`` and
the person where they are now.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LayerConfig:
    # Gap at which an approach is stopped. It has to cover whatever the gap
    # measurement misses (see README: the Franka sphere model is up to 6.5 cm
    # smaller than the links).
    stop_gap_m: float = 0.10
    # Gap at which an approach starts to be slowed.
    slow_gap_m: float = 0.30
    # How long the person keeps closing in before a stop takes effect: one
    # control period of sensing delay plus the arm's lag behind its command.
    reaction_s: float = 0.25
    # The closing speed used is the largest of this many recent steps, so a
    # waving hand does not release the robot on every backswing.
    speed_window_steps: int = 10

    def __post_init__(self):
        if not 0.0 < self.stop_gap_m < self.slow_gap_m:
            raise ValueError("need 0 < stop_gap_m < slow_gap_m")
        if self.reaction_s < 0.0:
            raise ValueError("reaction_s must not be negative")
        if self.speed_window_steps < 1:
            raise ValueError("speed_window_steps must be at least 1")


class SpeedSeparationLayer:
    def __init__(self, config: LayerConfig, control_dt: float):
        if control_dt <= 0.0:
            raise ValueError("control_dt must be positive")
        self.config = config
        self.control_dt = float(control_dt)
        self.reset()

    def reset(self):
        self._closing = deque(maxlen=self.config.speed_window_steps)
        # Gap at the command sent last step, with the person where they were then.
        self._gap_after = None

    def filter(self, q_cmd, q_nom, gap, q_meas=None):
        """The command to send in place of the controller's ``q_nom``.

        Args:
            q_cmd: the command sent last step.
            q_nom: the command the controller proposes for this step.
            gap: ``gap(q) -> float``, robot-to-person distance at ``q`` (m).
            q_meas: measured joints, when the arm lags its command. The gap is
                then judged at whichever of the two is closer to the person.

        Returns:
            ``(q_safe, info)``. ``q_safe`` lies on the segment from ``q_cmd`` to
            ``q_nom``; ``info["scale"]`` is how far along it.
        """
        cfg = self.config
        q_cmd = np.asarray(q_cmd, dtype=float)
        q_nom = np.asarray(q_nom, dtype=float)
        gap_cmd = float(gap(q_cmd))
        gap_now = gap_cmd if q_meas is None else min(gap_cmd, float(gap(q_meas)))
        # The command has not changed since last step, so any drop in its gap
        # is the person's own motion.
        closing = 0.0
        if self._gap_after is not None:
            closing = max(0.0, (self._gap_after - gap_cmd) / self.control_dt)
        self._closing.append(closing)
        speed = max(self._closing)
        stop_gap = cfg.stop_gap_m + speed * cfg.reaction_s
        gap_nom = float(gap(q_nom))

        if gap_nom >= gap_cmd:
            scale = 1.0
            slow_gap = stop_gap + cfg.slow_gap_m - cfg.stop_gap_m
            mode = "pass" if gap_now >= slow_gap else "away"
        else:
            ramp = (gap_now - stop_gap) / (cfg.slow_gap_m - cfg.stop_gap_m)
            # Never step past the stop gap, however large the proposed step.
            cap = (gap_cmd - stop_gap) / (gap_cmd - gap_nom)
            scale = float(np.clip(min(ramp, cap), 0.0, 1.0))
            mode = "pass" if scale == 1.0 else "stop" if scale == 0.0 else "slow"

        if scale == 1.0:
            q_safe, self._gap_after = q_nom.copy(), gap_nom
        elif scale == 0.0:
            q_safe, self._gap_after = q_cmd.copy(), gap_cmd
        else:
            q_safe = q_cmd + scale * (q_nom - q_cmd)
            self._gap_after = float(gap(q_safe))
        info = {
            "mode": mode,
            "scale": scale,
            "gap_m": gap_now,
            "gap_nominal_m": gap_nom,
            "closing_speed_mps": speed,
            "stop_gap_m": stop_gap,
        }
        return q_safe, info
