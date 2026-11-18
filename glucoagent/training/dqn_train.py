import json
import time
from pathlib import Path

import numpy as np
import torch

from glucoagent.env.patient_env import PatientEnv
from glucoagent.agents.dqn import DQN
from glucoagent.patients.persona import resolve_persona, PERSONA_SEED

from glucoagent.config import save_config


def build_environment(cfg, patient_name, seed):
    """Builds the PatientEnv for training. The persona comes from `env.train_persona`."""
    env_cfg = cfg["env"]
    persona_rng = np.random.default_rng([seed, PERSONA_SEED])
    persona = resolve_persona(env_cfg.get("train_persona", "none"), patient_name, persona_rng)
    return PatientEnv(patient_name=patient_name,
                      action_mode=env_cfg["action_mode"],
                      n_days=env_cfg["n_days"],
                      cgm_noise=env_cfg["cgm_noise"],
                      persona=persona,
                      start_hour=env_cfg["start_hour"],
                      start_bg_range=tuple(env_cfg["start_bg_range"]),
                      warmup_min=env_cfg["warmup_min"],
                      body_seed=seed,
                      cgm_seed=seed)


def build_agent(cfg):
    """Builds the DQN agent."""
    seed = cfg.get("seed", 42)

    env = build_environment(cfg, cfg["training"]["train_patients"][0], seed)
    n_inputs = env.observation_space.shape[0]
    n_actions = env.action_space.n
    env.close()

    agent_cfg = cfg["agent"]
    agent = DQN(n_inputs=n_inputs,
                n_actions=n_actions,
                hidden_layers=tuple(agent_cfg["hidden_layers"]),
                gamma=agent_cfg["gamma"],
                epsilon_initial=agent_cfg["epsilon_initial"],
                epsilon_min=agent_cfg["epsilon_min"],
                alpha=agent_cfg["alpha"],
                buffer_size=agent_cfg["buffer_size"],
                batch_size=agent_cfg["batch_size"],
                max_gradient=agent_cfg["max_gradient"],
                min_replay_size=agent_cfg["min_replay_size"],
                target_update=agent_cfg["target_update"],
                epsilon_decay_steps=agent_cfg["epsilon_decay_steps"],
                optimizer=agent_cfg["optimizer"],
                loss=agent_cfg["loss"],
                agent_seed=seed,
                buffer_seed=seed)
    return agent


def _make_output_dir(cfg):
    output_dir = Path(cfg.get("output_dir"), cfg.get('run_name', 'dqn'))
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def train_one_episode(env, agent):
    """Trains for one training episode using the env and agent.
    
    Args:
        env: Environment to train on.
        agent: Agent to train.
    Returns:
        total_reward: Total reward of the episode.
        mean_loss: Mean Loss
        steps: Number or steps taken.
        Episode terminated or not    
    """
    state, _ = env.reset()
    state = np.asarray(state, dtype=np.float32)

    total_reward = 0.0
    losses = []

    steps = 0
    done = False
    while not done:
        action = agent.select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        next_state = np.asarray(next_state, dtype=np.float32)

        agent.memory.push(state, action, next_state, float(reward), bool(terminated))

        loss = agent.optimize_model()
        if loss is not None:
            losses.append(loss)

        state = next_state
        total_reward += reward
        steps += 1

        done = terminated or truncated

    return total_reward, np.mean(losses), steps, terminated


def train_dqn(cfg, agent=None, log_history=True, verbose=True):
    """Trains a DQN agent with the given config. No evaluation is done here.

    Args:
        cfg: Config loaded from yaml file.
        agent: Agent to train. A new agent is built if None.
        log_history: Writes config.yaml, history.json, train.log and final.pt to the output directory.
        verbose: Prints a line after every episode.

    Returns:
        (agent, history, output_dir).
    """
    train_cfg = cfg["training"]
    seed = cfg.get("seed", 42)
    patients = train_cfg["train_patients"]
    n_episodes = train_cfg["n_episodes"]

    if agent is None:
        agent = build_agent(cfg)

    episodes, patient_names, persona_ids, rewards, losses, epsilons, steps_taken, terminations = [], [], [], [], [], [], [], []
    logs = []
    start = time.time()

    for episode in range(1, n_episodes + 1):
        patient = patients[(episode - 1) % len(patients)]

        # New seed each episode so meals and starting glucose are different
        env = build_environment(cfg, patient, seed + episode)
        persona = env.persona.id if env.persona is not None else "none"
        reward, loss, steps, terminated = train_one_episode(env, agent)
        env.close()

        episodes.append(episode)
        patient_names.append(patient)
        persona_ids.append(persona)
        rewards.append(float(reward))
        losses.append(float(loss))
        epsilons.append(float(agent.epsilon))
        steps_taken.append(steps)
        terminations.append(bool(terminated))

        o = (f"ep {episode:5d}/{n_episodes} | {patient:<14} | {persona:<13} | reward {reward:8.2f} | "
             f"loss {loss:8.4f} | eps {agent.epsilon:.3f} | steps {steps:4d} | "
             f"{time.time() - start:6.0f}s")
        logs.append(o)
        if verbose:
            print(o)

    history = {
        "episode": episodes,
        "patient": patient_names,
        "persona": persona_ids,
        "reward": rewards,
        "loss": losses,
        "epsilon": epsilons,
        "steps": steps_taken,
        "terminated": terminations,
    }

    output_dir = None
    if log_history:
        output_dir = _make_output_dir(cfg)
        save_config(cfg, output_dir / "config.yaml")
        agent.savemodel(output_dir / "final.pt")

        with open(output_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        with open(output_dir / "train.log", "w") as f:
            f.write("\n".join(logs) + "\n")

        if verbose:
            print(f"Saved output to {output_dir}")

    return agent, history, output_dir
