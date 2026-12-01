# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tutorial 7: DeepMimic Agent

This tutorial demonstrates how to build a PPO agent for imitation learning.
Building on Tutorial 6 (Mimic environment), we now show:
1. How to configure a PPO agent for imitation learning
2. How to set up actor and critic networks with proper observation inputs
3. How to configure training parameters (learning rates, batch size, etc.)
4. How to run a simple training loop with the agent
5. Understanding the complete pipeline: Environment + Agent

IsaacLab and IsaacGym must be imported before torch is imported.

As many modules may import torch internally, it is best practice to simply detect the selected simulator
at the top and import it right away.
"""


from protomotions.launch.startup import run_reporting_failures


def main() -> None:
    # Keep backend selection and ordered imports inside the failure boundary.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulator",
        type=str,
        required=True,
        help="Simulator: 'isaacgym', 'isaaclab' or 'newton'; MuJoCo cannot build scenes",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        default=False,
        help="Use CPU only for simulation (experimental, GPU is default)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run without opening a simulator viewer",
    )
    args = parser.parse_args()

    # Import simulator before torch - isaacgym/isaaclab must be imported before torch
    # This also returns AppLauncher if using isaaclab, None otherwise
    from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

    AppLauncher = import_simulator_before_torch(args.simulator)

    # Now safe to import everything else including torch
    from protomotions.simulator.base_simulator.config import SimulatorConfig  # noqa: E402
    from protomotions.envs.base_env.env import BaseEnv  # noqa: E402
    from protomotions.envs.base_env.config import EnvConfig  # noqa: E402
    from protomotions.envs.motion_manager.config import MimicMotionManagerConfig  # noqa: E402
    from protomotions.envs.control.mimic_control import MimicControlConfig  # noqa: E402
    from protomotions.envs.obs.target_poses import (  # noqa: E402
        build_max_coords_target_poses,
    )
    from protomotions.envs.obs.humanoid import compute_humanoid_max_coords_observations  # noqa: E402
    from protomotions.envs.obs.humanoid_historical import compute_historical_actions_from_state  # noqa: E402
    from protomotions.envs.mdp_component import MdpComponent  # noqa: E402
    from protomotions.envs.rewards.meta import RewardMeta  # noqa: E402
    from protomotions.envs.rewards.regularization import (  # noqa: E402
        compute_action_smoothness,
    )
    from protomotions.envs.rewards.tracking import (  # noqa: E402
        compute_gav_rew,
        compute_gr_rew,
        compute_gt_rew,
        compute_gv_rew,
    )
    from protomotions.envs.terminations.tracking import max_body_pos_error  # noqa: E402
    from protomotions.envs.terminations.rule import TerminationRule  # noqa: E402
    from protomotions.components.motion_lib import MotionLibConfig  # noqa: E402
    from protomotions.components.terrains.config import TerrainConfig  # noqa: E402
    from protomotions.agents.ppo.config import (  # noqa: E402
        PPOAgentConfig,
        PPOActorConfig,
        PPOModelConfig,
    )
    from protomotions.agents.common.config import MLPWithConcatConfig, MLPLayerConfig  # noqa: E402
    from protomotions.agents.base_agent.config import OptimizerConfig  # noqa: E402
    from protomotions.envs.action import make_pd_action_config  # noqa: E402

    from protomotions.agents.evaluators.config import MimicEvaluatorConfig  # noqa: E402
    from protomotions.envs.terminations.tracking import (  # noqa: E402
        mean_body_pos_error,
        mean_body_rot_error,
    )
    from protomotions.utils.hydra_replacement import get_class  # noqa: E402
    import torch  # noqa: E402
    from pathlib import Path  # noqa: E402

    device = torch.device("cuda:0") if not args.cpu_only else torch.device("cpu")

    # Import factory functions
    from protomotions.simulator.factory import simulator_config  # noqa: E402
    from protomotions.robot_configs.factory import robot_config  # noqa: E402

    robot_cfg = robot_config("smpl")

    print("\n=== Robot Configuration ===")
    print("Robot type: smpl")
    print(f"Robot config class: {type(robot_cfg).__name__}")
    print(f"Number of actions: {robot_cfg.number_of_actions}")
    print(f"Number of DOFs: {robot_cfg.kinematic_info.num_dofs}")
    print(f"Number of bodies: {robot_cfg.kinematic_info.num_bodies}")
    print(f"Contact bodies: {robot_cfg.contact_bodies}")

    # Extra simulator parameters
    extra_simulator_params = {}
    if args.simulator == "isaaclab":
        app_launcher_flags = {"headless": args.headless, "device": str(device)}
        if not args.headless:
            app_launcher_flags["visualizer"] = ["kit"]
        app_launcher = AppLauncher(app_launcher_flags)
        simulation_app = app_launcher.app
        extra_simulator_params["simulation_app"] = simulation_app

    # Create simulator configuration
    simulator_cfg: SimulatorConfig = simulator_config(
        args.simulator,
        robot_cfg,
        headless=args.headless,
        num_envs=1 if args.simulator == "mujoco" else 4,
        experiment_name="deepmimic_tutorial",
    )

    print("\n=== Simulator Configuration ===")
    print(f"Simulator type: {args.simulator}")
    print(f"Simulator class: {get_class(simulator_cfg._target_).__name__}")
    print(f"Number of environments: {simulator_cfg.num_envs}")
    print(f"Device: {device}")
    print(f"Headless: {simulator_cfg.headless}")

    # Motion file for imitation learning
    motion_file = "examples/data/smpl_humanoid_sit_armchair.motion"

    print("\n=== DeepMimic Configuration ===")
    print(f"Motion file: {motion_file}")
    print("This tutorial shows how to train a policy to imitate this motion")

    # Configure modular components - this is key for imitation learning
    print("\n=== Modular Component Configuration ===")
    print("Using modular component system for DeepMimic:")
    print("  → MimicControl: Manages reference motion tracking")
    print("  → Observation components: Robot state + target poses")
    print("  → Reward components: Tracking rewards for imitation")
    print("  → Termination components: End on tracking failure")

    # Control component - MimicControl manages reference motion
    control_components = {
        "mimic": MimicControlConfig(
            bootstrap_on_episode_end=True,  # Continue at end of motion
        )
    }

    # Observation components - using factory functions
    observation_components = {
        # Current robot state
        "max_coords_obs": MdpComponent.from_kernel(
            compute_humanoid_max_coords_observations
        ),
        # Previous actions
        "previous_actions": MdpComponent.from_kernel(
            compute_historical_actions_from_state, history_steps=1
        ),
        # Mimic target poses - reference motion for policy to track
        "mimic_target_poses": MdpComponent.from_kernel(
            build_max_coords_target_poses, with_velocities=True
        ),
    }

    # Reward components - tracking rewards for imitation learning
    # Each kernel is bound with MdpComponent.from_kernel: its context inputs are its
    # parameter defaults, the recipe writes the weight
    reward_components = {
        "action_smoothness": MdpComponent.from_kernel(
            compute_action_smoothness,
            meta=RewardMeta(weight=-0.02),
        ),
        # The standard tracking rewards (position, rotation, velocity, angular velocity)
        # rh_rew was weight 0.0: RewardMeta refuses a zero weight, so it is dropped
        "gt_rew": MdpComponent.from_kernel(compute_gt_rew, meta=RewardMeta(weight=0.5)),
        "gr_rew": MdpComponent.from_kernel(compute_gr_rew, meta=RewardMeta(weight=0.3)),
        "gv_rew": MdpComponent.from_kernel(compute_gv_rew, meta=RewardMeta(weight=0.1)),
        "gav_rew": MdpComponent.from_kernel(compute_gav_rew, meta=RewardMeta(weight=0.1)),
    }

    # Termination components - end episode on tracking failure
    termination_components = {
        # Max 0.5m position error
        "tracking_error": TerminationRule(
            MdpComponent.from_kernel(max_body_pos_error), 0.5
        ),
    }

    print("\nControl Components:")
    print("  - 'mimic': MimicControl for reference motion management")
    print("\nObservation Components:")
    print("  - 'max_coords_obs': Current robot state")
    print("  - 'previous_actions': Action history")
    print("  - 'mimic_target_poses': Reference poses to track")
    print("\nReward Components:")
    print("  - Position, rotation, velocity tracking + action smoothness")
    print("\nTermination Components:")
    print("  - 'tracking_error': End episode if tracking error > 0.5m")

    from protomotions.components.scene_lib import (  # noqa: E402
        ObjectOptions,
        MeshSceneObject,
        Scene,
        SceneLibConfig,
        SceneLib,
    )

    # Define object physics properties
    chair_options = ObjectOptions(
        density=1000,
        fix_base_link=True,
        angular_damping=0.01,
        linear_damping=0.01,
        max_angular_velocity=100.0,
        vhacd_enabled=True,
        vhacd_params={
            "max_convex_hulls": 10,
            "max_num_vertices_per_ch": 64,
            "resolution": 300000,
        },
    )

    # Create scene with chair
    chair = MeshSceneObject(
        object_path="examples/data/armchair.usda"
        if args.simulator == "isaaclab"
        else "examples/data/armchair.urdf",
        options=chair_options,
        translation=(0.0, 0.9, 0.0),
        rotation=(0.0, 0.0, 0.0, 1.0),
    )

    scene = Scene(objects=[chair], humanoid_motion_id=0)

    # Create environment configuration with modular components
    env_config = EnvConfig(
        max_episode_length=300,
        # Modular components
        control_components=control_components,
        observation_components=observation_components,
        reward_components=reward_components,
        termination_components=termination_components,
        action_config=make_pd_action_config(robot_cfg),
        # Motion manager configuration
        motion_manager=MimicMotionManagerConfig(
            init_start_prob=1.0,  # Always start from beginning for consistent training
            resample_on_reset=False,  # Reset to current motion time instead of resampling
        ),
    )

    print("\n=== Environment Configuration ===")
    print("Environment type: BaseEnv with modular MimicControl")
    print(f"Episode length: {env_config.max_episode_length}")
    print(f"Control components: {list(control_components.keys())}")
    print(f"Observation components: {list(observation_components.keys())}")
    print(f"Reward components: {list(reward_components.keys())}")
    print(f"Termination components: {list(termination_components.keys())}")
    print(f"Resample on reset: {env_config.motion_manager.resample_on_reset}")


    # Create terrain with simple flat configuration
    from protomotions.components.terrains.terrain import Terrain  # noqa: E402
    from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator  # noqa: E402

    terrain_config = TerrainConfig()

    # Convert friction settings for the specific simulator
    # The default combine mode is MAX on every backend. Newton combines only by MAX
    # and IsaacGym only by AVERAGE; this rewrites the terrain for the backend's rule.
    terrain_config, simulator_cfg = convert_friction_for_simulator(terrain_config, simulator_cfg)

    terrain = Terrain(config=terrain_config, num_envs=simulator_cfg.num_envs, device=device)

    scene_lib_config = SceneLibConfig(scene_file=None)
    scene_lib = SceneLib(
        config=scene_lib_config,
        num_envs=simulator_cfg.num_envs,
        scenes=[scene],
        device=device,
        terrain=terrain,
    )

    motion_lib_config = MotionLibConfig(motion_file=motion_file)
    from protomotions.components.motion_lib import MotionLib  # noqa: E402

    motion_lib = MotionLib(config=motion_lib_config, device=device)

    from protomotions.utils.hydra_replacement import get_class  # noqa: E402

    SimulatorClass = get_class(simulator_cfg._target_)
    simulator = SimulatorClass(
        config=simulator_cfg,
        robot_config=robot_cfg,
        terrain=terrain,
        scene_lib=scene_lib,
        device=device,
        **extra_simulator_params,
    )

    # Create the environment with modular components
    env = BaseEnv(
        config=env_config,
        robot_config=robot_cfg,
        device=device,
        simulator=simulator,
        motion_lib=motion_lib,
        terrain=terrain,
        scene_lib=scene_lib,
    )

    print("\n=== Environment Initialization ===")
    print("BaseEnv with MimicControl created successfully")
    print(f"Motion library loaded: {env.reference_motion.motion_lib is not None}")
    print(f"Motion manager type: {type(env.reference_motion.motion_manager).__name__}")
    print(f"Control components: {list(env.control_manager.components.keys())}")

    # Reset environment and get initial observations
    print("\n=== Environment Reset ===")
    env.reset()
    print("Environment reset completed")

    obs = env.get_obs()
    print(f"Observations: {obs is not None}")
    print(f"Motion IDs: {env.reference_motion.motion_manager.motion_ids}")
    print(f"Motion times: {env.reference_motion.motion_manager.motion_times}")

    # Analyze observation structure
    print("\n=== Observation Structure from Reset ===")
    print(f"Observation keys from reset: {list(obs.keys())}")
    for key, value in obs.items():
        print(
            f"  '{key}': shape {value.shape}, range [{value.min().item():.3f}, {value.max().item():.3f}]"
        )

    # Now create the PPO agent configuration
    print("\n=== PPO Agent Configuration ===")

    # Define observation keys used by both actor and critic
    obs_keys = ["max_coords_obs", "mimic_target_poses"]

    # Actor configuration - maps observations to actions
    # Uses MLPWithConcatConfig: concatenates all observation keys and processes through MLP
    actor_config = PPOActorConfig(
        num_out=robot_cfg.kinematic_info.num_dofs,
        actor_logstd=-2.9,  # Initial log standard deviation for action noise
        in_keys=obs_keys,  # Observation keys to process
        mu_key="actor_trunk_out",  # Output key for the mean action
        mu_model=MLPWithConcatConfig(
            in_keys=obs_keys,  # Same observation keys
            out_keys=["actor_trunk_out"],  # Output key
            normalize_obs=True,  # Normalize observations
            norm_clamp_value=5,  # Clamp normalized values
            num_out=robot_cfg.number_of_actions,  # Output size (robot DOFs)
            layers=[  # Network architecture
                MLPLayerConfig(units=512, activation="relu"),
                MLPLayerConfig(units=512, activation="relu"),
                MLPLayerConfig(units=256, activation="relu"),
            ],
        ),
    )

    # Critic configuration - maps observations to value estimates
    # Uses same MLPWithConcatConfig pattern as actor
    critic_config = MLPWithConcatConfig(
        in_keys=obs_keys,  # Same observation keys as actor
        out_keys=["value"],  # Output key for value estimate
        normalize_obs=True,  # Normalize observations
        norm_clamp_value=5,  # Clamp normalized values
        num_out=1,  # Single value output
        layers=[  # Slightly smaller network for critic
            MLPLayerConfig(units=512, activation="relu"),
            MLPLayerConfig(units=256, activation="relu"),
        ],
    )

    print("Actor configuration:")
    print(f"  - Output size: {actor_config.num_out} (robot DOFs)")
    print(f"  - Log std: {actor_config.actor_logstd}")
    print(f"  - Input keys: {actor_config.in_keys}")
    print(f"  - Network layers: {len(actor_config.mu_model.layers)}")

    print("Critic configuration:")
    print(f"  - Output size: {critic_config.num_out} (value estimate)")
    print(f"  - Input keys: {critic_config.in_keys}")
    print(f"  - Network layers: {len(critic_config.layers)}")

    # Create PPO agent configuration
    agent_config = PPOAgentConfig(
        model=PPOModelConfig(
            actor=actor_config,
            critic=critic_config,
            actor_optimizer=OptimizerConfig(
                _target_="torch.optim.Adam",
                lr=2e-5,  # Learning rate for actor
            ),
            critic_optimizer=OptimizerConfig(
                _target_="torch.optim.Adam",
                lr=1e-4,  # Learning rate for critic (higher than actor)
            ),
        ),
        batch_size=128,  # Appropriate for 4 envs * 32 steps = 128 samples per rollout
        training_max_steps=2560,  # 20 epochs * 4 envs * 32 steps = 2560 total steps
        num_steps=32,  # Steps per rollout
        num_mini_epochs=4,  # Mini epochs per update
        gradient_clip_val=50.0,  # Gradient clipping for stability
        clip_critic_loss=True,  # Clip critic loss for stability
        evaluator=MimicEvaluatorConfig(
            metric_components={
                "gt_error": MdpComponent.from_kernel(mean_body_pos_error),
                "gr_error": MdpComponent.from_kernel(mean_body_rot_error),
            },
            failure_components={
                "gt_error": TerminationRule(
                    MdpComponent.from_kernel(mean_body_pos_error), 0.5
                ),
            },
            score_key="eval/success_rate",
        ),
    )

    print("\n=== PPO Agent Configuration ===")
    print("Agent type: PPO (Proximal Policy Optimization)")
    print(f"Batch size: {agent_config.batch_size} (4 envs × 32 steps = 128 samples)")
    print(f"Training max steps: {agent_config.training_max_steps} (≈20 epochs)")
    print(f"Steps per rollout: {agent_config.num_steps}")
    print(f"Mini epochs per update: {agent_config.num_mini_epochs}")
    print(f"Actor learning rate: {agent_config.model.actor_optimizer.lr}")
    print(f"Critic learning rate: {agent_config.model.critic_optimizer.lr}")
    print(f"Gradient clipping: {agent_config.gradient_clip_val}")
    print(f"Evaluation components: {list(agent_config.evaluator.metric_components.keys())}")

    print("\nAgent configuration finalized:")
    print(f"  - Model input keys: {agent_config.model.in_keys}")
    print(f"  - Model output keys: {agent_config.model.out_keys}")
    print(f"  - Actor output size: {agent_config.model.actor.num_out}")
    print(f"  - Critic output size: {agent_config.model.critic.num_out}")

    from lightning.fabric import Fabric  # noqa: E402
    from protomotions.utils.fabric_config import FabricConfig  # noqa: E402

    fabric_config = FabricConfig(
        devices=1,
        num_nodes=1,
        loggers=[],
        callbacks=[],
    )

    from dataclasses import asdict  # noqa: E402
    fabric: Fabric = Fabric(**asdict(fabric_config))
    fabric.launch()

    print("\n=== Fabric Configuration ===")
    print(f"Fabric accelerator: {fabric_config.accelerator}")
    print(f"Fabric device: {fabric.device}")
    print(f"Fabric precision: {fabric_config.precision}")

    # Create the agent with Fabric
    from protomotions.agents.ppo.agent import PPO  # noqa: E402

    output_dir = Path("./tutorial_7_output")  # Directory for saving checkpoints
    output_dir.mkdir(parents=True, exist_ok=True)
    agent = PPO(
        fabric=fabric,
        env=env,
        config=agent_config,
        root_dir=output_dir,
    )
    agent.setup()

    print("\n=== Agent Initialization ===")
    print("PPO agent created successfully")
    print(f"Agent device: {agent.device}")
    print(f"Max epochs calculated: {agent.max_epochs}")
    print(f"Agent has actor: {hasattr(agent, 'actor')}")
    print(f"Agent has critic: {hasattr(agent, 'critic')}")
    print(f"Training will run for {agent.max_epochs} epochs")

    # Reset environment and get initial observations
    print("\n=== Environment and Agent Reset ===")
    env.reset()
    obs = env.get_obs()

    print("Environment reset completed")
    print(f"Observation keys from reset: {list(obs.keys())}")

    # Show how agent processes observations
    print("\n=== Agent Action Generation ===")
    with torch.no_grad():  # No gradients needed for inference
        obs_td = agent.obs_dict_to_tensordict(obs)
        agent_outs = agent.model(obs_td)

    print("Agent processed observations:")
    print(f"  - Input observation keys: {list(obs.keys())}")
    print(f"  - Generated actions shape: {agent_outs['action'].shape}")
    print(f"  - Action log probabilities shape: {agent_outs['neglogp'].shape}")
    print(f"  - Value estimates shape: {agent_outs['value'].shape}")
    print(f"  - Actions range: [{agent_outs['action'].min().item():.3f}, {agent_outs['action'].max().item():.3f}]")
    print(f"  - Values range: [{agent_outs['value'].min().item():.3f}, {agent_outs['value'].max().item():.3f}]")

    # Run actual training using the agent's fit function
    print("\n=== Starting Agent Training ===")
    print("Running actual PPO training for 20 epochs:")
    print("  - Agent will learn to imitate the reference motion")
    print("  - Training progress will be displayed")
    print("  - You can watch the robot improve over time")
    print("Camera controls during training:")
    print("  L - start/stop recording")
    print("  ; - cancel recording")
    print("  O - toggle camera target")
    print("  Q - close simulator")

    try:
        # Use the agent's fit function for training
        # This runs the complete PPO training loop
        # Training parameters are set in the agent_config above
        agent.fit()

        print("\nTraining completed successfully!")
        print("Agent has learned to imitate the reference motion")

    except KeyboardInterrupt:
        print("\nTraining stopped by user")
    except SystemExit as exit_request:
        # A viewer may request a successful exit instead of ending its loop.
        code = exit_request.code
        if code is not None and (not isinstance(code, int) or code != 0):
            raise

    # Failure must reach the reporter before a backend close can terminate.
    env.close()

    print("\n=== Tutorial Summary ===")
    print("This tutorial demonstrated the complete DeepMimic pipeline:")
    print("")
    print("1. Modular Environment Components:")
    print("   - MimicControl: Manages reference motion and provides ref_state context")
    print("   - Observation components: max_coords_obs, mimic_target_poses, previous_actions")
    print("   - Reward components: Position, rotation, velocity tracking + smoothness")
    print("   - Termination components: End episode on tracking failure")
    print("")
    print("2. PPO Agent Configuration:")
    print("   - Actor network: Maps observations to actions using MLPWithConcatConfig")
    print("   - Critic network: Maps observations to value estimates")
    print("   - in_keys: Specify which observation components to use")
    print("")
    print("3. Training Parameters:")
    print("   - Learning rates (actor vs critic)")
    print("   - Batch size and training steps")
    print("   - Gradient clipping for stability")
    print("")
    print("Key DeepMimic Concepts:")
    print("- Modular Design: All components configured via dictionaries")
    print("- Context System: MimicControl provides ref_state for rewards/observations")
    print("- Termination: Episodes end when tracking error exceeds threshold")
    print("- Policy Learning: Neural network learns to reproduce reference motion")
    print("")
    print("Builds on Tutorial 6: Adds PPO agent training to modular mimic environment")
    print("This completes the full pipeline: Simulator → Environment → Agent!")


if __name__ == "__main__":
    run_reporting_failures(main)
