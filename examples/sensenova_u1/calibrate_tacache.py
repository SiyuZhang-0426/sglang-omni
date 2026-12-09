# SPDX-License-Identifier: Apache-2.0
"""Calibrate TACache skip tables for SenseNova-U1 on one GPU.

Runs the calibration prompts through text-to-image or interleaved generation at the serving resolution, schedule and guidance, records the guided velocity of every denoising step, and writes one skip table per threshold preset. A table only fits the step count and timestep shift it was calibrated with; the server rejects other schedules.

Example:
    python examples/sensenova_u1/calibrate_tacache.py --model-path /models/SenseNova-U1-8B-MoT-SFT \
        --prompts calibration_prompts.txt --mode t2i --width 2048 --height 2048 --output-dir tacache_2048
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sglang_omni.models.sensenova_u1.interleave.decode import (
    GRAPH_BUCKETS,
    GraphDecoder,
    fuse_weights,
)
from sglang_omni.models.sensenova_u1.interleave.generation import (
    GenerationRequest,
    ImageOptions,
    InterleaveGenerator,
    SamplingOptions,
)
from sglang_omni.models.sensenova_u1.interleave.umm import INTERLEAVE_SYSTEM_MESSAGE
from sglang_omni.models.sensenova_u1.tacache import (
    SKIP_PRESETS,
    CalibrationRecord,
    CalibrationRecorder,
    build_skip_table,
    guided_velocity_hook,
    model_step_count,
)
from sglang_omni.vendor.sensenova_u1 import register


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--prompts",
        required=True,
        help="one prompt per line; use prompts outside the evaluation sets",
    )
    parser.add_argument("--mode", choices=["t2i", "interleave"], required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--timestep-shift", type=float, default=3.0)
    parser.add_argument(
        "--max-new-tokens", type=int, default=4096, help="interleave mode"
    )
    parser.add_argument(
        "--presets", default="safe,mild", help=f"comma list of {sorted(SKIP_PRESETS)}"
    )
    parser.add_argument("--output-dir", required=True)
    arguments = parser.parse_args()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompts = [
        line.strip()
        for line in Path(arguments.prompts).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    register()
    tokenizer = AutoTokenizer.from_pretrained(arguments.model_path)
    model = (
        AutoModel.from_pretrained(arguments.model_path, torch_dtype=torch.bfloat16)
        .eval()
        .cuda()
    )
    records: list[CalibrationRecord] = []
    if arguments.mode == "t2i":
        timesteps = model._apply_time_schedule(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            torch.linspace(0.0, 1.0, arguments.num_steps + 1), arguments.timestep_shift
        ).tolist()
        for seed, prompt in enumerate(prompts):
            records.append(CalibrationRecord())
            with guided_velocity_hook(
                model, CalibrationRecorder(records[-1], timesteps), arguments.cfg_scale
            ):
                model.t2i_generate(
                    tokenizer,
                    prompt,
                    image_size=(arguments.width, arguments.height),
                    cfg_scale=arguments.cfg_scale,
                    timestep_shift=arguments.timestep_shift,
                    num_steps=arguments.num_steps,
                    seed=seed,
                )
            print(f"calibrated {len(records)}/{len(prompts)}", flush=True)
    else:
        generator = InterleaveGenerator(
            model,
            tokenizer,
            GraphDecoder(
                fuse_weights(model.language_model, max_positions=GRAPH_BUCKETS[-1][0])
            ),
        )
        generator.calibration_records = records
        for seed, prompt in enumerate(prompts):
            generator.generate(
                GenerationRequest(
                    prompt=prompt,
                    images=[],
                    system_message=INTERLEAVE_SYSTEM_MESSAGE,
                    think_mode=True,
                    max_new_tokens=arguments.max_new_tokens,
                    seed=seed,
                    sampling=SamplingOptions(
                        temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0
                    ),
                    image_options=ImageOptions(
                        width=arguments.width,
                        height=arguments.height,
                        num_steps=arguments.num_steps,
                        cfg_scale=arguments.cfg_scale,
                        img_cfg_scale=1.0,
                        cfg_norm="none",
                        timestep_shift=arguments.timestep_shift,
                        enable_timestep_shift=True,
                        cfg_interval=(0.0, 1.0),
                        t_eps=0.02,
                        max_images=10,
                    ),
                )
            )
            print(
                f"prompt {seed + 1}/{len(prompts)}: {len(records)} images recorded",
                flush=True,
            )
    (output_dir / "calibration_records.json").write_text(
        json.dumps([record.to_json() for record in records]), encoding="utf-8"
    )
    for name in arguments.presets.split(","):
        thresholds = SKIP_PRESETS[name]
        table = build_skip_table(records, thresholds)
        table.save(str(output_dir / f"{name}.json"), thresholds, len(records))
        print(
            f"{name}: the model runs {model_step_count(table)} of {arguments.num_steps} steps",
            flush=True,
        )


if __name__ == "__main__":
    main()
