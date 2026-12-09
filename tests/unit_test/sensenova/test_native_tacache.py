# SPDX-License-Identifier: Apache-2.0
"""TACache in the native SenseNova-U1 text-to-image stage."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base

from sglang_omni.models.sensenova_u1.native.generation import (
    TACACHE_TABLE_ENV,
    SenseNovaU1GenerationStage,
)
from sglang_omni.models.sensenova_u1.native.options import (
    ClassifierFreeGuidanceNormalization,
)
from sglang_omni.models.sensenova_u1.native.sampling import SenseNovaU1SamplingParams
from sglang_omni.models.sensenova_u1.tacache import (
    SkipTable,
    SkipThresholds,
    model_step_count,
)
from tests.unit_test.fixtures.sensenova import (
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
)

STEPS = 12
SHIFT = 3.0


@pytest.fixture(autouse=True)
def cpu_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )


@pytest.fixture
def skip_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SkipTable:
    """A table for the STEPS-step schedule that allows three skipped steps everywhere."""
    model = tiny_sensenova_model()
    timesteps = model._apply_time_schedule(
        torch.linspace(0.0, 1.0, STEPS + 1), SHIFT
    ).tolist()  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    table = SkipTable(
        timesteps=timesteps[:STEPS],
        step_intervals=[0.1] * (STEPS - 1),
        log_norm_rates=[0.0] * (STEPS - 1),
        turn_angles=[0.0] * (STEPS - 1),
        max_skipped_steps=[3] * (STEPS - 1),
    )
    path = tmp_path / "mild.json"
    table.save(
        str(path), SkipThresholds(norm_change=1.0, turn=1.0, max_skipped_steps=3), 1
    )
    monkeypatch.setenv(TACACHE_TABLE_ENV, str(path))
    return table


def request(
    num_inference_steps: int,
    cfg_norm: ClassifierFreeGuidanceNormalization = "none",
) -> Req:
    sampling = SenseNovaU1SamplingParams(
        prompt="a red apple",
        width=64,
        height=64,
        num_inference_steps=num_inference_steps,
        guidance_scale=4.0,
        cfg_norm=cfg_norm,
        timestep_shift=SHIFT,
        seed=7,
        generator_device="cpu",
    )
    generation_request = Req(sampling_params=sampling)
    sampling.apply_request_extra(generation_request)
    return generation_request


def counted_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SenseNovaU1GenerationStage, Mock]:
    stage = SenseNovaU1GenerationStage(
        tiny_sensenova_model(), tiny_sensenova_tokenizer()
    )
    predict = Mock(
        wraps=stage.model._t2i_predict_v
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    monkeypatch.setattr(stage.model, "_t2i_predict_v", predict)
    return stage, predict


@torch.no_grad()
def test_table_schedule_skips_model_steps(
    monkeypatch: pytest.MonkeyPatch, skip_table: SkipTable
) -> None:
    stage, predict = counted_stage(monkeypatch)
    images = stage.forward(request(STEPS), None).output
    assert predict.call_count == 2 * model_step_count(skip_table) < 2 * STEPS
    assert all(torch.isfinite(image).all() for image in images)


@torch.no_grad()
def test_other_schedules_run_every_step(
    monkeypatch: pytest.MonkeyPatch, skip_table: SkipTable
) -> None:
    """The one-step server warmup and other step counts run without the table."""
    stage, predict = counted_stage(monkeypatch)
    for steps in (1, STEPS + 2):
        predict.reset_mock()
        stage.forward(request(steps), None)
        assert predict.call_count == 2 * steps


@pytest.mark.parametrize("cfg_norm", ["global", "channel", "cfg_zero_star"])
@torch.no_grad()
def test_guidance_normalization_runs_every_step(
    monkeypatch: pytest.MonkeyPatch,
    skip_table: SkipTable,
    cfg_norm: ClassifierFreeGuidanceNormalization,
) -> None:
    stage, predict = counted_stage(monkeypatch)
    stage.forward(request(STEPS, cfg_norm=cfg_norm), None)
    assert predict.call_count == 2 * STEPS


@torch.no_grad()
def test_multiple_prompts_run_every_step(
    monkeypatch: pytest.MonkeyPatch, skip_table: SkipTable
) -> None:
    stage, predict = counted_stage(monkeypatch)
    batch = request(STEPS)
    batch.prompt = ["a red apple", "a blue bowl"]
    batch.extra["dynamic_batch_seeds"] = [7, 11]
    images = stage.forward(batch, None).output
    assert len(images) == 2
    assert predict.call_count == 2 * STEPS


def test_cache_dit_and_tacache_are_exclusive(
    monkeypatch: pytest.MonkeyPatch, skip_table: SkipTable
) -> None:
    monkeypatch.setenv("SGLANG_CACHE_DIT_ENABLED", "true")
    with pytest.raises(ValueError, match="set one of them"):
        SenseNovaU1GenerationStage(tiny_sensenova_model(), tiny_sensenova_tokenizer())
