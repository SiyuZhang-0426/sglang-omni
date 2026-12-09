# SPDX-License-Identifier: Apache-2.0
"""TACache calibration, skip decisions and the hooks into the SenseNova-U1 denoising loops."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.sensenova_u1.interleave.decode import EagerDecoder
from sglang_omni.models.sensenova_u1.interleave.generation import (
    GenerationRequest,
    ImageOptions,
    InterleaveGenerator,
    SamplingOptions,
)
from sglang_omni.models.sensenova_u1.tacache import (
    CalibrationRecord,
    CalibrationRecorder,
    SkipTable,
    SkipThresholds,
    VelocityExtrapolator,
    build_skip_table,
    guided_velocity_hook,
    model_step_count,
)
from sglang_omni.pipeline.umm import UMMRequestError
from tests.unit_test.fixtures.sensenova import (
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
)

GREEDY = SamplingOptions(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0)


def schedule(step_count: int) -> list[float]:
    return torch.linspace(0.0, 1.0, step_count + 1).tolist()


def recorded(
    velocities: list[torch.Tensor], timesteps: list[float]
) -> CalibrationRecord:
    record = CalibrationRecord()
    for t, velocity in zip(timesteps, velocities, strict=False):
        record.observe(t, velocity)
    return record


def test_skip_table_allows_long_runs_only_where_the_velocity_is_steady() -> None:
    timesteps = schedule(12)
    steady = [torch.ones(64) * (1 + 0.001 * step) for step in range(12)]
    generator = torch.Generator().manual_seed(0)
    erratic = [torch.randn(64, generator=generator) for _ in range(12)]
    thresholds = SkipThresholds(
        norm_change=0.03, turn=0.3, max_skipped_steps=4, std_margin=0.0
    )
    steady_table = build_skip_table([recorded(steady, timesteps)], thresholds)
    erratic_table = build_skip_table([recorded(erratic, timesteps)], thresholds)
    assert len(steady_table.max_skipped_steps) == 11
    assert max(steady_table.max_skipped_steps) == 4
    assert erratic_table.max_skipped_steps == [1] * 11
    assert model_step_count(erratic_table) == 12
    assert model_step_count(steady_table) < 12


def test_extrapolator_follows_the_table_and_runs_the_edge_steps() -> None:
    step_count = 14
    table = SkipTable(
        timesteps=schedule(step_count)[:step_count],
        step_intervals=[1 / step_count] * (step_count - 1),
        log_norm_rates=[0.0] * (step_count - 1),
        turn_angles=[0.0] * (step_count - 1),
        max_skipped_steps=[3] * (step_count - 1),
    )
    extrapolator = VelocityExtrapolator(table, schedule(step_count))
    computed = []
    for step in range(step_count):
        if extrapolator.can_skip(step):
            extrapolator.extrapolate(step)
        else:
            computed.append(step)
            extrapolator.observe(
                step, torch.full((8,), float(step + 1)) + torch.arange(8.0) * step
            )
    assert {0, 1, step_count - 2, step_count - 1} <= set(computed)
    assert len(computed) == model_step_count(table)
    assert extrapolator.skipped_steps == step_count - len(computed) > 0
    with pytest.raises(ValueError, match="another schedule"):
        VelocityExtrapolator(table, schedule(step_count + 1))


def test_extrapolation_continues_an_exponential_velocity() -> None:
    """A velocity that only grows at the calibrated rate is reproduced exactly."""
    step_count = 10
    rate = 0.7
    interval = 1 / step_count
    timesteps = schedule(step_count)
    direction = torch.tensor([1.0, 2.0, -1.0])
    velocities = [
        direction * math.exp(rate * interval * step) for step in range(step_count)
    ]
    table = build_skip_table(
        [recorded(velocities, timesteps)],
        SkipThresholds(norm_change=1.0, turn=1.0, max_skipped_steps=3, std_margin=0.0),
    )
    extrapolator = VelocityExtrapolator(table, timesteps)
    extrapolator.observe(1, velocities[1])
    extrapolator.observe(2, velocities[2] + torch.tensor([0.0, 0.0, 1e-3]))
    assert extrapolator.can_skip(3)
    torch.testing.assert_close(
        extrapolator.extrapolate(3), velocities[3], atol=2e-3, rtol=1e-3
    )


def test_tables_round_trip_in_the_reference_format(tmp_path: Path) -> None:
    timesteps = schedule(6)
    table = build_skip_table(
        [recorded([torch.ones(4) * (step + 1) for step in range(6)], timesteps)],
        SkipThresholds(norm_change=0.5, turn=0.5, max_skipped_steps=2),
    )
    path = tmp_path / "table.json"
    table.save(
        str(path), SkipThresholds(norm_change=0.5, turn=0.5, max_skipped_steps=2), 1
    )
    assert SkipTable.load(str(path)) == table


@torch.no_grad()
def test_text_to_image_hook_skips_both_guidance_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_sensenova_model()
    tokenizer = tiny_sensenova_tokenizer()
    step_count = 12
    timesteps = model._apply_time_schedule(
        torch.linspace(0.0, 1.0, step_count + 1), 3.0
    ).tolist()  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    predict = Mock(
        wraps=model._t2i_predict_v
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    monkeypatch.setattr(model, "_t2i_predict_v", predict)
    record = CalibrationRecord()
    generate = dict(
        image_size=(32, 32),
        cfg_scale=4.0,
        timestep_shift=3.0,
        num_steps=step_count,
        seed=0,
    )
    with guided_velocity_hook(model, CalibrationRecorder(record, timesteps), 4.0):
        reference = model.t2i_generate(tokenizer, "a cat", **generate)
    assert predict.call_count == 2 * step_count and len(record.timesteps) == step_count
    table = SkipTable(
        timesteps=timesteps[:step_count],
        step_intervals=[0.1] * (step_count - 1),
        log_norm_rates=[0.0] * (step_count - 1),
        turn_angles=[0.0] * (step_count - 1),
        max_skipped_steps=[3] * (step_count - 1),
    )
    predict.reset_mock()
    with guided_velocity_hook(model, VelocityExtrapolator(table, timesteps), 4.0):
        skipped = model.t2i_generate(tokenizer, "a cat", **generate)
    assert predict.call_count == 2 * model_step_count(table) < 2 * step_count
    assert skipped.shape == reference.shape and torch.isfinite(skipped).all()


@torch.no_grad()
def test_interleave_denoising_runs_the_model_only_on_computed_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_sensenova_model()
    generator = InterleaveGenerator(
        model, tiny_sensenova_tokenizer(), EagerDecoder(model.language_model)
    )
    predict = Mock(
        wraps=model._t2i_predict_v
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    monkeypatch.setattr(model, "_t2i_predict_v", predict)
    tokens = generator.tokens
    script = [tokens.image_start]
    monkeypatch.setattr(
        "sglang_omni.models.sensenova_u1.interleave.generation.TokenSampler",
        lambda options, prompt, vocabulary, seed: lambda logits: torch.tensor(
            [script.pop(0) if script else tokens.end_of_turn]
        ),
    )
    step_count = 12
    timesteps = model._apply_time_schedule(
        torch.linspace(0.0, 1.0, step_count + 1), 3.0
    ).tolist()  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    table = SkipTable(
        timesteps=timesteps[:step_count],
        step_intervals=[0.1] * (step_count - 1),
        log_norm_rates=[0.0] * (step_count - 1),
        turn_angles=[0.0] * (step_count - 1),
        max_skipped_steps=[3] * (step_count - 1),
    )
    options = ImageOptions(
        width=32,
        height=32,
        num_steps=step_count,
        cfg_scale=4.0,
        img_cfg_scale=1.0,
        cfg_norm="none",
        timestep_shift=3.0,
        enable_timestep_shift=True,
        cfg_interval=(0.0, 1.0),
        t_eps=0.02,
        max_images=1,
        skip_table=table,
    )
    request = GenerationRequest(
        prompt="draw",
        images=[],
        system_message="",
        think_mode=True,
        max_new_tokens=8,
        seed=0,
        sampling=GREEDY,
        image_options=options,
    )
    generator.generate(request)
    assert predict.call_count == 2 * model_step_count(table)
    other_schedule = replace(options, num_steps=step_count + 2)
    with pytest.raises(UMMRequestError, match="another schedule"):
        generator.generate(replace(request, image_options=other_schedule))
    assert predict.call_count == 2 * model_step_count(table)
