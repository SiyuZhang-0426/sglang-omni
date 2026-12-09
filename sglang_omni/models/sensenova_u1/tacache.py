# SPDX-License-Identifier: Apache-2.0
"""TACache: training-free skipping of SenseNova-U1 denoising steps.

Trajectory-aware caching (Liu et al., Accelerating Rectified Flow Models via Trajectory-Aware Caching, NeurIPS 2026). Calibration generations measure, along the Euler schedule, how fast the guided velocity changes its norm and how far it turns. The skip table built from them bounds how many following steps may replace the model with an extrapolation of the last computed velocity. Records and tables keep the field names of the authors' Apache-2.0 release, whose tables load unchanged.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel

EPSILON = 1e-8
TABLE_FORMAT = "tacache_skip_table_v1"
# The first two and the last two steps always run the model.
PROTECTED_EDGE_STEPS = 2


@dataclass(frozen=True, kw_only=True)
class SkipThresholds:
    """How much velocity change one run of skipped steps may span."""

    # Accumulated |d log ||v|| / dt| * dt.
    norm_change: float
    # Accumulated turn of the velocity direction, in radians.
    turn: float
    max_skipped_steps: int
    # Calibration curves are mean + std_margin * std over the records.
    std_margin: float = 1.0


SKIP_PRESETS: dict[str, SkipThresholds] = {
    "safe": SkipThresholds(norm_change=0.02, turn=0.2, max_skipped_steps=4),
    "mild": SkipThresholds(norm_change=0.03, turn=0.3, max_skipped_steps=6),
}


@dataclass(kw_only=True)
class CalibrationRecord:
    """Statistics of the guided velocity at every step of one generation."""

    timesteps: list[float] = field(default_factory=list)
    step_intervals: list[float | None] = field(default_factory=list)
    pair_intervals: list[float | None] = field(default_factory=list)
    velocity_norms: list[float] = field(default_factory=list)
    log_norm_rates: list[float | None] = field(default_factory=list)
    orthogonal_rates: list[float | None] = field(default_factory=list)
    previous: torch.Tensor | None = None

    def observe(self, t: float, velocity: torch.Tensor) -> None:
        flat = velocity.detach().reshape(-1).float()
        norm = flat.norm()
        if self.timesteps:
            interval = max(abs(self.timesteps[-1] - t), EPSILON)
            self.step_intervals[-1] = interval
            previous = self.previous
            assert previous is not None
            previous_norm = previous.norm()
            acceleration = (flat - previous) / interval
            along = (acceleration * previous).sum() / (
                (previous * previous).sum() + EPSILON
            )
            self.pair_intervals.append(interval)
            self.log_norm_rates.append(
                float(
                    (torch.log(norm + EPSILON) - torch.log(previous_norm + EPSILON))
                    / interval
                )
            )
            self.orthogonal_rates.append(
                float((acceleration - along * previous).norm())
            )
        else:
            self.pair_intervals.append(None)
            self.log_norm_rates.append(None)
            self.orthogonal_rates.append(None)
        self.timesteps.append(float(t))
        self.step_intervals.append(None)
        self.velocity_norms.append(float(norm))
        self.previous = flat

    def to_json(self) -> dict[str, list[float | None]]:
        return {
            "t": self.timesteps,
            "dt_update": self.step_intervals,
            "dt_pair": self.pair_intervals,
            "v_norm": self.velocity_norms,
            "k": self.log_norm_rates,
            "r_norm": self.orthogonal_rates,
        }


@dataclass(frozen=True, kw_only=True)
class SkipTable:
    """Per-step curves of a calibrated schedule; index i describes the transition after step i + 1."""

    timesteps: list[float]
    step_intervals: list[float]
    log_norm_rates: list[float]
    turn_angles: list[float]
    max_skipped_steps: list[int]

    def fits(self, timesteps: list[float]) -> bool:
        """Whether a schedule of len(timesteps) - 1 steps is the calibrated one."""
        return len(self.timesteps) == len(timesteps) - 1 and bool(
            np.allclose(self.timesteps, timesteps[:-1], rtol=1e-4, atol=1e-6)
        )

    @classmethod
    def load(cls, path: str) -> SkipTable:
        table = json.loads(Path(path).read_text(encoding="utf-8"))
        if table.get("format") != TABLE_FORMAT:
            raise ValueError(f"{path} is not a TACache skip table")
        else:
            return cls(
                timesteps=[float(value) for value in table["full_timesteps"]],
                step_intervals=[float(value) for value in table["dt_update_used"]],
                log_norm_rates=[float(value) for value in table["k_off_used"]],
                turn_angles=[float(value) for value in table["r_dt_over_v_off_used"]],
                max_skipped_steps=[int(value) for value in table["h_max_off"]],
            )

    def save(self, path: str, thresholds: SkipThresholds, record_count: int) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "format": TABLE_FORMAT,
                    "tau_k": thresholds.norm_change,
                    "tau_theta": thresholds.turn,
                    "h_cap": thresholds.max_skipped_steps,
                    "lambda_std": thresholds.std_margin,
                    "num_calib_records": record_count,
                    "full_timesteps": self.timesteps,
                    "dt_update_used": self.step_intervals,
                    "k_off_used": self.log_norm_rates,
                    "r_dt_over_v_off_used": self.turn_angles,
                    "h_max_off": self.max_skipped_steps,
                },
                indent=1,
            ),
            encoding="utf-8",
        )


def conservative_curve(rows: list[list[float | None]], std_margin: float) -> np.ndarray:
    values = np.asarray(
        [[math.nan if value is None else value for value in row] for row in rows],
        dtype=np.float64,
    )
    # A column without values (the first turn angle) stays NaN; callers slice it off.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=0) + std_margin * np.nanstd(values, axis=0)


def build_skip_table(
    records: list[CalibrationRecord], thresholds: SkipThresholds
) -> SkipTable:
    """Aggregates calibration records of one schedule into a skip table."""
    lengths = {len(record.timesteps) for record in records}
    if not records or len(lengths) != 1 or min(lengths) < 2:
        raise ValueError(
            "calibration needs records of one schedule with at least two steps"
        )
    else:
        pass
    step_count = lengths.pop()
    turn_rows = []
    for record in records:
        # The last step has no following interval; it reuses the interval before it.
        record.step_intervals[-1] = record.pair_intervals[-1]
        turn_rows.append(
            [None]
            + [
                rate * interval / (norm + EPSILON)
                for rate, interval, norm in zip(
                    record.orthogonal_rates[1:],
                    record.pair_intervals[1:],
                    record.velocity_norms[:-1],
                    strict=True,
                )
            ]
        )
    step_intervals = conservative_curve(
        [record.step_intervals for record in records], thresholds.std_margin
    )[: step_count - 1]
    log_norm_rates = conservative_curve(
        [record.log_norm_rates for record in records], thresholds.std_margin
    )[1:]
    turn_angles = conservative_curve(turn_rows, thresholds.std_margin)[1:]
    if not (np.isfinite(log_norm_rates).all() and np.isfinite(turn_angles).all()):
        raise ValueError("calibration produced non-finite statistics")
    else:
        pass
    max_skipped_steps = []
    for start in range(step_count - 1):
        limit = min(thresholds.max_skipped_steps, step_count - 1 - start)
        norm_steps = 0
        norm_total = 0.0
        for index in range(start, start + limit):
            norm_total += abs(log_norm_rates[index]) * abs(step_intervals[index])
            if norm_total > thresholds.norm_change:
                break
            else:
                norm_steps += 1
        turn_steps = 0
        turn_total = 0.0
        for index in range(start, start + limit):
            turn_total += turn_angles[index]
            if turn_total > thresholds.turn:
                break
            else:
                turn_steps += 1
        max_skipped_steps.append(max(1, min(norm_steps, turn_steps)))
    return SkipTable(
        timesteps=records[0].timesteps,
        step_intervals=step_intervals.tolist(),
        log_norm_rates=log_norm_rates.tolist(),
        turn_angles=turn_angles.tolist(),
        max_skipped_steps=max_skipped_steps,
    )


def model_step_count(table: SkipTable) -> int:
    """How many steps of the table's schedule run the model, replaying the decisions of VelocityExtrapolator."""
    step_count = len(table.timesteps)
    remaining_skips = 0
    computed = 0
    for step in range(step_count):
        is_protected = (
            step < PROTECTED_EDGE_STEPS or step >= step_count - PROTECTED_EDGE_STEPS
        )
        if not is_protected and remaining_skips > 0 and computed > 1:
            remaining_skips -= 1
        else:
            remaining_skips = (
                max(
                    1,
                    min(
                        table.max_skipped_steps[step],
                        step_count - PROTECTED_EDGE_STEPS - step,
                    ),
                )
                - 1
                if computed > 0 and not is_protected
                else 0
            )
            computed += 1
    return computed


def unit_orthogonal(vector: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """vector minus its projection on reference, scaled to unit norm, in float32."""
    vector = vector.float()
    reference = reference.float()
    projection = (vector * reference).sum() / (reference * reference).sum().clamp_min(
        EPSILON
    )
    orthogonal = vector - projection * reference
    return orthogonal / orthogonal.norm().clamp_min(EPSILON)


class VelocityExtrapolator:
    """Decides, for one generation, which steps skip the model and what velocity they use instead."""

    def __init__(self, table: SkipTable, timesteps: list[float]) -> None:
        step_count = len(timesteps) - 1
        if not table.fits(timesteps):
            raise ValueError(
                "the TACache table was calibrated on another schedule; recalibrate for these steps and shift"
            )
        else:
            pass
        self.table = table
        self.step_count = step_count
        self.velocity: torch.Tensor | None = None
        self.direction: torch.Tensor | None = None
        self.remaining_skips = 0
        self.skipped_steps = 0

    def is_protected(self, step: int) -> bool:
        return (
            step < PROTECTED_EDGE_STEPS
            or step >= self.step_count - PROTECTED_EDGE_STEPS
        )

    def can_skip(self, step: int) -> bool:
        return (
            not self.is_protected(step)
            and self.remaining_skips > 0
            and self.velocity is not None
            and self.direction is not None
        )

    def extrapolate(self, step: int) -> torch.Tensor:
        """The velocity of a skipped step: the last one, rescaled along its calibrated norm change and turned toward its last change."""
        velocity = self.velocity
        direction = self.direction
        assert velocity is not None and direction is not None
        transition = step - 1
        interval = max(self.table.step_intervals[transition], EPSILON)
        current = velocity.float()
        turned = unit_orthogonal(direction, current)
        extrapolated = (
            current * math.exp(self.table.log_norm_rates[transition] * interval)
            + self.table.turn_angles[transition]
            * current.norm().clamp_min(EPSILON)
            * turned
        )
        self.velocity = extrapolated.to(velocity.dtype)
        self.remaining_skips -= 1
        self.skipped_steps += 1
        return self.velocity

    def observe(self, step: int, velocity: torch.Tensor) -> None:
        """Takes the velocity of a step that ran the model."""
        previous = self.velocity
        self.remaining_skips = 0
        if previous is not None and not self.is_protected(step):
            self.direction = unit_orthogonal(velocity - previous, previous)
            allowed = min(
                self.table.max_skipped_steps[step],
                self.step_count - PROTECTED_EDGE_STEPS - step,
            )
            self.remaining_skips = max(1, allowed) - 1
        else:
            pass
        self.velocity = velocity.detach()


class CalibrationRecorder:
    """Records every step of one generation and never skips one."""

    def __init__(self, record: CalibrationRecord, timesteps: list[float]) -> None:
        self.record = record
        self.timesteps = timesteps

    def can_skip(self, step: int) -> bool:
        return False

    def extrapolate(self, step: int) -> torch.Tensor:
        raise AssertionError("calibration runs every step")

    def observe(self, step: int, velocity: torch.Tensor) -> None:
        self.record.observe(self.timesteps[step], velocity)


class StepPolicy(Protocol):
    def can_skip(self, step: int) -> bool: ...

    def extrapolate(self, step: int) -> torch.Tensor: ...

    def observe(self, step: int, velocity: torch.Tensor) -> None: ...


@contextmanager
def guided_velocity_hook(
    model: NEOChatModel, policy: StepPolicy, cfg_scale: float
) -> Iterator[None]:
    """Applies a step policy inside the vendored text-to-image loop for one generation.

    The loop predicts each guidance branch with its own call, the conditional branch first; a skipped step answers both calls with the extrapolated guided velocity, which the loop's guidance then leaves unchanged.
    """
    original = (
        model._t2i_predict_v
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    branch_count = 2 if cfg_scale > 1 else 1
    calls = 0
    conditional: torch.Tensor | None = None
    skipped: torch.Tensor | None = None

    def predict(
        input_embeds: torch.Tensor,
        indexes_image: torch.Tensor,
        attn_mask: dict[str, torch.Tensor | None],
        past_key_values: DynamicCache,
        t: torch.Tensor,
        z: torch.Tensor,
        image_token_num: int,
        image_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        nonlocal calls, conditional, skipped
        step, branch = divmod(calls, branch_count)
        calls += 1
        if branch == 0 and policy.can_skip(step):
            skipped = policy.extrapolate(step)
            return skipped
        elif branch == 1 and skipped is not None:
            return skipped
        else:
            output = original(
                input_embeds,
                indexes_image,
                attn_mask,
                past_key_values,
                t,
                z,
                image_token_num,
                image_size=image_size,
            )
        if branch_count == 1:
            policy.observe(step, output)
        elif branch == 0:
            skipped = None
            conditional = output
        else:
            assert conditional is not None
            policy.observe(step, output + cfg_scale * (conditional - output))
        return output

    model._t2i_predict_v = predict  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    try:
        yield
    finally:
        model._t2i_predict_v = original  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
