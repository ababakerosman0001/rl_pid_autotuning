import argparse
import os
import yaml
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure

import sys
sys.path.insert(0, os.path.dirname(__file__))
from environment_wrapper import PIDTuningEnv


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_env(config: dict, rank: int = 0):
    def _init():
        env = PIDTuningEnv(config=config.get("environment", {}))
        env = Monitor(env)
        return env
    return _init


def build_policy_kwargs(config: dict) -> dict:
    net_cfg = config.get("network", {})
    return {
        "net_arch": {
            "pi": net_cfg.get("actor_layers", [256, 256]),
            "qf": net_cfg.get("critic_layers", [256, 256]),
        },
        "activation_fn": torch.nn.ReLU,
    }


def train(config_path: str, output_dir: str):
    config = load_config(config_path)
    rl_cfg = config.get("sac", {})
    train_cfg = config.get("training", {})

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "best_model"), exist_ok=True)

    train_env = DummyVecEnv([make_env(config)])
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=rl_cfg.get("gamma", 0.99),
    )

    eval_env = DummyVecEnv([make_env(config)])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        training=False,
    )

    policy_kwargs = build_policy_kwargs(config)

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=rl_cfg.get("learning_rate", 3e-4),
        buffer_size=rl_cfg.get("buffer_size", 1_000_000),
        learning_starts=rl_cfg.get("learning_starts", 5000),
        batch_size=rl_cfg.get("batch_size", 256),
        tau=rl_cfg.get("tau", 0.005),
        gamma=rl_cfg.get("gamma", 0.99),
        train_freq=rl_cfg.get("train_freq", 1),
        gradient_steps=rl_cfg.get("gradient_steps", 1),
        ent_coef=rl_cfg.get("ent_coef", "auto"),
        target_entropy=rl_cfg.get("target_entropy", "auto"),
        use_sde=rl_cfg.get("use_sde", False),
        policy_kwargs=policy_kwargs,
        verbose=1,
        device=rl_cfg.get("device", "auto"),
        tensorboard_log=os.path.join(output_dir, "logs"),
    )

    new_logger = configure(os.path.join(output_dir, "logs"), ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)

    checkpoint_cb = CheckpointCallback(
        save_freq=train_cfg.get("checkpoint_freq", 10_000),
        save_path=os.path.join(output_dir, "checkpoints"),
        name_prefix="sac_pid",
        save_vecnormalize=True,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(output_dir, "best_model"),
        log_path=os.path.join(output_dir, "logs"),
        eval_freq=train_cfg.get("eval_freq", 5_000),
        n_eval_episodes=train_cfg.get("n_eval_episodes", 10),
        deterministic=True,
        render=False,
    )

    callbacks = CallbackList([checkpoint_cb, eval_cb])

    total_timesteps = train_cfg.get("total_timesteps", 1_000_000)

    print(f"Starting SAC training for {total_timesteps:,} timesteps")
    print(f"Output directory: {output_dir}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        log_interval=train_cfg.get("log_interval", 100),
        progress_bar=True,
    )

    model.save(os.path.join(output_dir, "final_model"))
    train_env.save(os.path.join(output_dir, "vec_normalize.pkl"))

    print("Training complete.")
    print(f"Final model saved to {output_dir}/final_model.zip")


def evaluate(model_path: str, vec_normalize_path: str, n_episodes: int = 20, config_path: str = None):
    config = load_config(config_path) if config_path else {}

    env = DummyVecEnv([make_env(config)])
    env = VecNormalize.load(vec_normalize_path, env)
    env.training = False
    env.norm_reward = False

    model = SAC.load(model_path, env=env)

    episode_rewards = []
    episode_lengths = []
    iae_list = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        gains_history = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += float(reward[0])
            steps += 1
            if info[0].get("gains"):
                gains_history.append(info[0]["gains"])

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        print(f"Episode {ep+1:3d}: reward={total_reward:8.2f}  steps={steps}")

    print(f"\nEvaluation over {n_episodes} episodes:")
    print(f"  Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Mean length: {np.mean(episode_lengths):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAC PID Autotuner Training")
    parser.add_argument("--config", type=str, default="configs/rl_config.yaml")
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--vec-normalize", type=str, default=None)
    parser.add_argument("--n-episodes", type=int, default=20)
    args = parser.parse_args()

    if args.eval:
        evaluate(args.model_path, args.vec_normalize, args.n_episodes, args.config)
    else:
        train(args.config, args.output)
