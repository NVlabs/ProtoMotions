# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the packaged motion library subset script."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

from protomotions.components.motion_lib import MotionLib, MotionLibConfig


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "subset_motion_lib.py"

FPS = 30.0
NUM_FRAMES = [4, 3, 5]
# One goal frame per clip, as scripts/samp_detect_goal_states.py writes them:
# frame 2 of clip 0, frame 1 of clip 1 and frame 3 of clip 2.
GOAL_FRAMES = [2, 5, 10]


def _load_script_module():
    spec = spec_from_file_location("subset_motion_lib", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _packaged_library(*, goal_states: bool):
    num_frames = torch.tensor(NUM_FRAMES)
    total = int(num_frames.sum())
    frame_ids = torch.arange(total, dtype=torch.float32)
    library = {
        "gts": frame_ids.reshape(total, 1, 1).repeat(1, 2, 3),
        "grs": torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(total, 2, 1),
        "gvs": torch.zeros(total, 2, 3),
        "gavs": torch.zeros(total, 2, 3),
        "dvs": torch.zeros(total, 1),
        "dps": frame_ids.reshape(total, 1).clone(),
        "contacts": torch.ones(total, 2, dtype=torch.bool),
        "length_starts": torch.tensor([0, 4, 7]),
        "motion_num_frames": num_frames,
        "motion_lengths": (num_frames - 1) / FPS,
        "motion_dt": torch.full((len(NUM_FRAMES),), 1.0 / FPS),
        "motion_weights": torch.tensor([1.0, 2.0, 3.0]),
        "motion_files": ("a.motion", "b.motion", "c.motion"),
    }
    if goal_states:
        mask = torch.zeros(total, dtype=torch.bool)
        mask[GOAL_FRAMES] = True
        library["goal_states"] = mask
    return library


def test_subset_keeps_goal_states_of_the_selected_motions(tmp_path):
    module = _load_script_module()
    source = tmp_path / "annotated.pt"
    output = tmp_path / "subset.pt"
    torch.save(_packaged_library(goal_states=True), source)

    # sample_every=2 keeps clips 0 and 2 (frames 0-3 and 7-11 of the source).
    module.subset_motion_lib(str(source), str(output), sample_every=2)

    saved = torch.load(output, weights_only=False)
    assert saved["dps"][:, 0].tolist() == [0, 1, 2, 3, 7, 8, 9, 10, 11]
    assert saved["goal_states"].dtype == torch.bool
    assert saved["goal_states"].tolist() == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
        False,
    ]

    full = MotionLib(MotionLibConfig(motion_file=str(source)), device="cpu")
    subset = MotionLib(MotionLibConfig(motion_file=str(output)), device="cpu")
    assert subset.has_goal_states()
    torch.testing.assert_close(
        subset.get_goal_state_times(torch.tensor([0, 1])),
        full.get_goal_state_times(torch.tensor([0, 2])),
    )


def test_subset_of_library_without_goal_states_has_none(tmp_path):
    module = _load_script_module()
    source = tmp_path / "plain.pt"
    output = tmp_path / "subset.pt"
    torch.save(_packaged_library(goal_states=False), source)

    module.subset_motion_lib(str(source), str(output), sample_every=2)

    saved = torch.load(output, weights_only=False)
    assert "goal_states" not in saved
    assert saved["motion_num_frames"].tolist() == [4, 5]
    assert saved["length_starts"].tolist() == [0, 4]
    assert saved["motion_weights"].tolist() == [1.0, 3.0]
    assert saved["motion_files"] == ("a.motion", "c.motion")
    subset = MotionLib(MotionLibConfig(motion_file=str(output)), device="cpu")
    assert not subset.has_goal_states()
