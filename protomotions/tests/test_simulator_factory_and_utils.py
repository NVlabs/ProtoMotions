# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for simulator factory dispatch and material conversion utilities."""

import sys
import types
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

import protomotions.simulator.factory as simulator_factory
import protomotions.simulator.base_simulator.utils as simulator_utils
from protomotions.components.terrains.config import (
    CombineMode,
    TerrainConfig,
    TerrainSimConfig,
)
from protomotions.simulator.base_simulator.config import (
    DomainRandomizationConfig,
    FrictionDomainRandomizationConfig,
    SimParams,
    SimulatorConfig,
)
from protomotions.simulator.base_simulator.simulator_state import StateConversion
from protomotions.simulator.base_simulator.utils import (
    _compute_effective_friction_range,
    _convert_material_to_combine_mode,
    _friction_ranges_match,
    build_motion_data,
    convert_friction_for_combine_mode,
    convert_friction_for_simulator,
    get_simulator_friction_combine_mode,
)


@dataclass
class _FakeSimParams:
    fps: int = 120
    decimation: int = 2


@dataclass
class _FakeSimulatorConfig:
    sim: _FakeSimParams = field(default_factory=_FakeSimParams)
    headless: bool = False
    num_envs: int = 1
    experiment_name: str = "default"
    _target_: str = "fake.Target"
    w_last: bool = False
    copied_default: list = field(default_factory=lambda: ["fresh"])


def _install_fake_sim_config(monkeypatch, simulator_name, class_name):
    module = types.ModuleType(f"protomotions.simulator.{simulator_name}.config")
    setattr(module, class_name, _FakeSimulatorConfig)
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_simulator_factory_dispatches_config_classes_and_builds_config(monkeypatch):
    for simulator_name, class_name in [
        ("isaacgym", "IsaacGymSimulatorConfig"),
        ("isaaclab", "IsaacLabSimulatorConfig"),
        ("newton", "NewtonSimulatorConfig"),
        ("mujoco", "MujocoSimulatorConfig"),
    ]:
        _install_fake_sim_config(monkeypatch, simulator_name, class_name)
        assert (
            simulator_factory.get_simulator_config_class(simulator_name)
            is _FakeSimulatorConfig
        )

    robot_config = SimpleNamespace(
        simulation_params=SimpleNamespace(newton=_FakeSimParams(fps=240, decimation=4))
    )
    config = simulator_factory.simulator_config(
        "newton",
        robot_config=robot_config,
        headless=True,
        num_envs=8,
        experiment_name="unit",
    )

    assert isinstance(config, _FakeSimulatorConfig)
    assert config.sim.fps == 240
    assert config.headless is True
    assert config.num_envs == 8
    assert config.experiment_name == "unit"

    with pytest.raises(ValueError, match="Unsupported simulator"):
        simulator_factory.get_simulator_config_class("unknown")


def test_update_simulator_config_for_test_adds_missing_params_and_new_fields(
    monkeypatch,
):
    monkeypatch.setattr(
        simulator_factory,
        "get_simulator_config_class",
        lambda simulator_name: _FakeSimulatorConfig,
    )
    # The swap now import-checks the new backend's _target_; the fake names a fake
    # class, so stub the resolver (the real resolution is covered by its own test).
    monkeypatch.setattr(simulator_factory, "get_class", lambda path: object)
    current = SimpleNamespace(
        _target_="old.Target",
        w_last=True,
        sim=_FakeSimParams(fps=30, decimation=1),
    )
    robot_config = SimpleNamespace(simulation_params=SimpleNamespace())

    updated = simulator_factory.update_simulator_config_for_test(
        current,
        "newton",
        robot_config,
    )

    assert updated is current
    assert updated._target_ == "fake.Target"
    assert updated.w_last is False
    assert updated.sim.fps == 120
    assert updated.copied_default == ["fresh"]
    assert robot_config.simulation_params.newton.fps == 120

    robot_config.simulation_params.mujoco = None
    robot_config.simulation_params.__dataclass_fields__ = {
        "newton": object(),
        "mujoco": object(),
    }
    with pytest.raises(ValueError, match="does not have simulation_params"):
        simulator_factory.update_simulator_config_for_test(
            current, "mujoco", robot_config
        )


def test_update_simulator_config_for_test_refuses_an_unimportable_backend(monkeypatch):
    # The backend to swap to must be importable; if its class cannot be resolved
    # (uninstalled or renamed), refuse by name at the swap rather than crashing at
    # build. A simulator target is import-order-sensitive, so config_schema's bundle
    # load skips it and the check lands here, where the launcher has already imported
    # the backend in the right order (before torch).
    monkeypatch.setattr(
        simulator_factory,
        "get_simulator_config_class",
        lambda simulator_name: _FakeSimulatorConfig,
    )

    def _unimportable(path):
        raise ImportError(f"No module named {path.split('.')[0]!r}")

    monkeypatch.setattr(simulator_factory, "get_class", _unimportable)
    current = SimpleNamespace(
        _target_="old.Target",
        w_last=True,
        sim=_FakeSimParams(fps=30, decimation=1),
    )
    robot_config = SimpleNamespace(
        simulation_params=SimpleNamespace(newton=_FakeSimParams())
    )
    with pytest.raises(ValueError, match="simulator 'newton'.*not importable"):
        simulator_factory.update_simulator_config_for_test(
            current, "newton", robot_config
        )


def test_update_simulator_config_for_test_does_not_import_isaaclab(monkeypatch):
    monkeypatch.setattr(
        simulator_factory,
        "get_simulator_config_class",
        lambda simulator_name: _FakeSimulatorConfig,
    )

    def _must_not_import(path):
        raise AssertionError(f"imported {path}")

    monkeypatch.setattr(simulator_factory, "get_class", _must_not_import)
    current = SimpleNamespace(_target_="old.Target", w_last=True, sim=_FakeSimParams())
    robot_config = SimpleNamespace(
        simulation_params=SimpleNamespace(isaaclab=_FakeSimParams())
    )

    updated = simulator_factory.update_simulator_config_for_test(
        current, "isaaclab", robot_config
    )
    assert updated._target_ == "fake.Target"


def test_build_motion_data_maps_recorded_fields_and_fills_missing_values():
    recorded_motion = {
        "gts": [torch.ones(2, 3), torch.ones(2, 3) * 2.0],
        "grs": [torch.ones(2, 4), torch.ones(2, 4)],
        "contacts": [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])],
        "ignored": [torch.tensor([99.0])],
    }

    motion_data = build_motion_data(recorded_motion, fps=30, num_dof=3)

    assert motion_data["fps"] == 30
    assert motion_data["state_conversion"] is StateConversion.COMMON
    assert motion_data["rigid_body_pos"].shape == (2, 2, 3)
    assert motion_data["dof_pos"].shape == (2, 3)
    assert motion_data["dof_vel"].shape == (2, 3)
    assert torch.equal(motion_data["rigid_body_vel"], torch.zeros(2, 2, 3))
    assert motion_data["rigid_body_contacts"].dtype is torch.bool
    assert "ignored" not in motion_data

    without_contacts = build_motion_data(
        {
            "gts": [torch.zeros(1, 3)],
            "grs": [torch.zeros(1, 4)],
            "gvs": [torch.ones(1, 3)],
            "gavs": [torch.ones(1, 3)],
        },
        fps=60,
        num_dof=0,
    )
    assert "rigid_body_contacts" not in without_contacts


def test_friction_range_helpers_cover_combine_modes_and_validation():
    assert CombineMode.from_str("AVERAGE") is CombineMode.AVERAGE
    with pytest.raises(ValueError, match="not a valid CombineMode"):
        CombineMode.from_str("invalid")

    assert _friction_ranges_match((1.0, 2.0), (1.0, 2.0 + 1e-7), 1e-6)
    assert not _friction_ranges_match((1.0, 2.0), (1.0, 2.1), 1e-6)
    assert _compute_effective_friction_range((0.5, 1.5), 1.0, CombineMode.AVERAGE) == (
        0.75,
        1.25,
    )
    assert _compute_effective_friction_range((0.5, 1.5), 1.0, CombineMode.MIN) == (
        0.5,
        1.0,
    )
    assert _compute_effective_friction_range((0.5, 1.5), 1.0, CombineMode.MAX) == (
        1.0,
        1.5,
    )
    assert _compute_effective_friction_range((0.5, 1.5), 2.0, CombineMode.MULTIPLY) == (
        1.0,
        3.0,
    )
    assert _compute_effective_friction_range(None, 1.0, CombineMode.MAX) is None

    with pytest.raises(ValueError, match="Unknown combine mode"):
        _compute_effective_friction_range((0.5, 1.5), 1.0, object())

    with pytest.raises(ValueError, match="Unsupported target mode"):
        _convert_material_to_combine_mode(
            TerrainSimConfig(),
            None,
            (0.5, 1.0),
            (0.5, 1.0),
            (0.0, 0.1),
            SimpleNamespace(value="min"),
        )


def test_convert_friction_for_combine_mode_preserves_effective_ranges():
    terrain = TerrainSimConfig(
        static_friction=1.0,
        dynamic_friction=0.8,
        restitution=0.2,
        combine_mode=CombineMode.AVERAGE,
    )
    friction = FrictionDomainRandomizationConfig(
        body_indices=[0],
        static_friction_range=(0.5, 1.5),
        dynamic_friction_range=(0.4, 1.2),
        restitution_range=(0.0, 0.4),
    )

    same_terrain, same_friction = convert_friction_for_combine_mode(
        terrain,
        friction,
        CombineMode.AVERAGE,
    )
    assert same_terrain is terrain
    assert same_friction is friction

    max_terrain, max_friction = convert_friction_for_combine_mode(
        terrain,
        friction,
        CombineMode.MAX,
    )
    assert max_terrain.combine_mode is CombineMode.MAX
    assert max_terrain.static_friction == pytest.approx(0.75)
    assert max_friction.static_friction_range == pytest.approx((0.75, 1.25))

    average_terrain, average_friction = convert_friction_for_combine_mode(
        max_terrain,
        max_friction,
        CombineMode.AVERAGE,
    )
    assert average_terrain.combine_mode is CombineMode.AVERAGE
    assert average_friction.static_friction_range == pytest.approx((0.75, 1.75))

    no_dr_terrain, no_dr_friction = convert_friction_for_combine_mode(
        terrain,
        None,
        CombineMode.MAX,
        default_robot_friction=0.6,
        default_robot_restitution=0.1,
    )
    assert no_dr_terrain.combine_mode is CombineMode.MAX
    assert no_dr_terrain.static_friction == pytest.approx(0.8)
    assert no_dr_terrain.dynamic_friction == pytest.approx(0.7)
    assert no_dr_terrain.restitution == pytest.approx(0.15)
    assert no_dr_friction is None

    # Without randomization the robot keeps its baseline; MAX cannot lower 1.2 to
    # the requested 1.1.
    with pytest.raises(ValueError, match="configure a friction range"):
        convert_friction_for_combine_mode(
            terrain,
            None,
            CombineMode.MAX,
            default_robot_friction=1.2,
            default_robot_restitution=0.1,
        )


def test_convert_friction_for_combine_mode_rejects_mismatched_conversion(monkeypatch):
    terrain = TerrainSimConfig(
        static_friction=1.0,
        dynamic_friction=0.8,
        restitution=0.2,
        combine_mode=CombineMode.AVERAGE,
    )
    friction = FrictionDomainRandomizationConfig(
        body_indices=[0],
        static_friction_range=(0.5, 1.5),
        dynamic_friction_range=(0.4, 1.2),
        restitution_range=(0.0, 0.4),
    )

    def _bad_convert(
        terrain_sim_config,
        friction_dr_config,
        expected_static,
        expected_dynamic,
        expected_restitution,
        target_mode,
        **fixed_robots,
    ):
        return TerrainSimConfig(
            static_friction=9.0,
            dynamic_friction=9.0,
            restitution=9.0,
            combine_mode=target_mode,
        ), friction_dr_config

    monkeypatch.setattr(
        simulator_utils,
        "_convert_material_to_combine_mode",
        _bad_convert,
    )

    with pytest.raises(ValueError, match="effective range mismatch"):
        simulator_utils.convert_friction_for_combine_mode(
            terrain,
            friction,
            CombineMode.MAX,
        )


def test_convert_friction_for_simulator_handles_required_and_optional_modes():
    assert get_simulator_friction_combine_mode("newton") is CombineMode.MAX
    assert get_simulator_friction_combine_mode("isaacgym") is CombineMode.AVERAGE
    assert get_simulator_friction_combine_mode("mujoco") is None

    terrain = TerrainConfig(
        sim_config=TerrainSimConfig(
            static_friction=1.0, combine_mode=CombineMode.AVERAGE
        )
    )
    simulator = SimulatorConfig(
        _target_="protomotions.simulator.newton.simulator.NewtonSimulator",
        w_last=True,
        headless=True,
        num_envs=2,
        sim=SimParams(),
        experiment_name="unit",
        domain_randomization=DomainRandomizationConfig(
            friction=FrictionDomainRandomizationConfig(body_indices=[0])
        ),
    )

    adjusted_terrain, adjusted_simulator = convert_friction_for_simulator(
        terrain,
        simulator,
    )
    assert adjusted_terrain.sim_config.combine_mode is CombineMode.MAX
    assert adjusted_simulator.domain_randomization.friction.static_friction_range[
        0
    ] == pytest.approx(0.75)

    unchanged_terrain, unchanged_simulator = convert_friction_for_simulator(
        terrain,
        SimulatorConfig(
            _target_="protomotions.simulator.mujoco.simulator.MujocoSimulator",
            w_last=True,
            headless=True,
            num_envs=2,
            sim=SimParams(),
            experiment_name="unit",
        ),
    )
    assert unchanged_terrain is terrain
    assert unchanged_simulator._target_.endswith("MujocoSimulator")

    terrain_without_sim = TerrainConfig(sim_config=None)
    assert (
        convert_friction_for_simulator(terrain_without_sim, simulator)[0]
        is terrain_without_sim
    )
    assert convert_friction_for_simulator(None, simulator)[0] is None
    already_max = TerrainConfig(
        sim_config=TerrainSimConfig(combine_mode=CombineMode.MAX)
    )
    assert convert_friction_for_simulator(already_max, simulator)[0] is already_max


@pytest.mark.parametrize(
    ("simulator_name", "target_mode"),
    [("newton", CombineMode.MAX), ("isaacgym", CombineMode.AVERAGE)],
)
@pytest.mark.parametrize("source_mode", list(CombineMode))
@pytest.mark.parametrize(
    "configured_fields",
    [
        ("static", "dynamic", "restitution"),
        (),
        ("static",),
        ("dynamic",),
        ("restitution",),
        ("static", "dynamic"),
        ("static", "restitution"),
        ("dynamic", "restitution"),
    ],
)
def test_convert_friction_for_simulator_maps_partial_ranges(
    simulator_name, target_mode, source_mode, configured_fields
):
    source_ranges = {
        "static": (0.2, 0.8),
        "dynamic": (0.3, 0.9),
        "restitution": (0.05, 0.35),
    }
    ground_values = {
        "static": 1.0,
        "dynamic": 0.8,
        "restitution": 0.2,
    }
    friction = FrictionDomainRandomizationConfig(
        body_indices=[0],
        static_friction_range=(
            source_ranges["static"] if "static" in configured_fields else None
        ),
        dynamic_friction_range=(
            source_ranges["dynamic"] if "dynamic" in configured_fields else None
        ),
        restitution_range=(
            source_ranges["restitution"] if "restitution" in configured_fields else None
        ),
    )
    terrain = TerrainConfig(
        sim_config=TerrainSimConfig(
            static_friction=ground_values["static"],
            dynamic_friction=ground_values["dynamic"],
            restitution=ground_values["restitution"],
            combine_mode=source_mode,
        )
    )
    simulator = SimulatorConfig(
        _target_=f"protomotions.simulator.{simulator_name}.simulator.Simulator",
        w_last=True,
        headless=True,
        num_envs=2,
        sim=SimParams(),
        experiment_name="unit",
        domain_randomization=DomainRandomizationConfig(friction=friction),
    )

    no_friction_range = not ({"static", "dynamic"} & set(configured_fields))
    if (
        simulator_name == "newton"
        and source_mode is not target_mode
        and no_friction_range
    ):
        # Without a friction range every robot shape keeps the baseline 1.0; the
        # dynamic ground 0.8 asks for less under every other rule, which MAX cannot
        # give.
        with pytest.raises(ValueError, match="configure a friction range"):
            convert_friction_for_simulator(terrain, simulator)
        return

    adjusted_terrain, adjusted_simulator = convert_friction_for_simulator(
        terrain, simulator
    )
    adjusted_friction = adjusted_simulator.domain_randomization.friction
    assert adjusted_terrain.sim_config.combine_mode is target_mode

    for field_name in ("static", "dynamic", "restitution"):
        source_range = (
            source_ranges[field_name] if field_name in configured_fields else None
        )
        target_range = getattr(adjusted_friction, f"{field_name}_friction_range", None)
        if field_name == "restitution":
            target_range = adjusted_friction.restitution_range
        assert (target_range is None) is (source_range is None)
        target_ground = (
            adjusted_terrain.sim_config.restitution
            if field_name == "restitution"
            else getattr(adjusted_terrain.sim_config, f"{field_name}_friction")
        )
        if source_range is None:
            if no_friction_range and field_name != "restitution":
                # The robot keeps its baseline 1.0 and the terrain alone reproduces
                # the contact (IsaacGym's AVERAGE reaches every value asked here).
                baseline = (1.0, 1.0)
                assert _compute_effective_friction_range(
                    baseline, target_ground, target_mode
                ) == pytest.approx(
                    _compute_effective_friction_range(
                        baseline, ground_values[field_name], source_mode
                    )
                )
            continue

        source_effective = _compute_effective_friction_range(
            source_range,
            ground_values[field_name],
            source_mode,
        )
        target_effective = _compute_effective_friction_range(
            target_range, target_ground, target_mode
        )
        assert target_range[0] >= 0.0
        assert target_effective == pytest.approx(source_effective)


@pytest.mark.parametrize("source_mode", list(CombineMode))
def test_isaaclab_keeps_source_combine_mode_and_partial_ranges(source_mode):
    friction = FrictionDomainRandomizationConfig(
        body_indices=[0],
        static_friction_range=None,
        dynamic_friction_range=(0.3, 0.9),
        restitution_range=None,
    )
    terrain = TerrainConfig(sim_config=TerrainSimConfig(combine_mode=source_mode))
    simulator = SimulatorConfig(
        _target_="protomotions.simulator.isaaclab.simulator.Simulator",
        w_last=False,
        headless=True,
        num_envs=2,
        sim=SimParams(),
        experiment_name="unit",
        domain_randomization=DomainRandomizationConfig(friction=friction),
    )

    adjusted_terrain, adjusted_simulator = convert_friction_for_simulator(
        terrain, simulator
    )

    assert adjusted_terrain is terrain
    assert adjusted_simulator is simulator


def test_restitution_only_randomization_keeps_the_friction_baseline():
    """A block that randomizes only restitution leaves every robot shape at the
    friction baseline, exactly like no block: the terrain alone carries the friction
    conversion and the block's friction ranges stay omitted, while its restitution
    range is rewritten for the target mode."""
    terrain = TerrainSimConfig(
        static_friction=1.0,
        dynamic_friction=0.8,
        restitution=0.2,
        combine_mode=CombineMode.AVERAGE,
    )
    friction = FrictionDomainRandomizationConfig(
        body_indices=[0],
        static_friction_range=None,
        dynamic_friction_range=None,
        restitution_range=(0.0, 0.4),
    )

    adjusted_terrain, adjusted_friction = convert_friction_for_combine_mode(
        terrain, friction, CombineMode.MAX, default_robot_friction=0.6
    )
    assert adjusted_terrain.combine_mode is CombineMode.MAX
    assert adjusted_terrain.static_friction == pytest.approx(0.8)
    assert adjusted_terrain.dynamic_friction == pytest.approx(0.7)
    assert adjusted_terrain.restitution == pytest.approx(0.1)
    assert adjusted_friction.body_indices == [0]
    assert adjusted_friction.static_friction_range is None
    assert adjusted_friction.dynamic_friction_range is None
    assert adjusted_friction.restitution_range == pytest.approx((0.1, 0.3))

    # The baseline 1.2 sits above the requested 1.1 and 1.0; MAX cannot lower it.
    with pytest.raises(ValueError, match="configure a friction range"):
        convert_friction_for_combine_mode(
            terrain, friction, CombineMode.MAX, default_robot_friction=1.2
        )
