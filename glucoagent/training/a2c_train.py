import json
import time

import numpy as np

from glucoagent.agents.a2c import A2C
from glucoagent.buffer.rollout_buffer import RolloutBuffer

from glucoagent.config import save_config
from glucoagent.training.common import build_environment, make_output_dir


def build_agent(cfg):
    """Builds the A2C agent"""
    seed = cfg.get("seed", 42)

    env = build_environment(cfg, cfg["training"]["train_patients"][0], seed)
    n_inputs = env.observation_space.shape[0]
    n_actions = env.action_space.n
    env.close()

    agent_cfg = cfg["agent"]
    agent = A2C(n_inputs=n_inputs,
                n_actions=n_actions,
                hidden_layers=tuple(agent_cfg["hidden_layers"]),
                gamma=agent_cfg["gamma"],
                gae_lambda=agent_cfg["gae_lambda"],
                normalize_advantage=agent_cfg["normalize_advantage"],
                init_action=agent_cfg["init_action"],
                init_bias=agent_cfg["init_bias"],
                normalize_obs=agent_cfg["normalize_obs"],
                alpha=agent_cfg["alpha"],
                value_coef=agent_cfg["value_coef"],
                entropy_coef=agent_cfg["entropy_coef"],
                max_gradient=agent_cfg["max_gradient"],
                optimizer=agent_cfg["optimizer"],
                loss=agent_cfg["loss"],
                agent_seed=seed)
    return agent


def _start_episode(cfg, episode):
    """Starts the given episode. Returns its environment, patient and first state."""
    patients = cfg["training"]["train_patients"]
    patient = patients[(episode - 1) % len(patients)]

    env = build_environment(cfg, patient, cfg.get("seed", 42) + episode)  # New seed each episode so meals and starting glucose are different
    state, _ = env.reset()
    persona = env.persona.id if env.persona is not None else "none"
    return {"env": env, "patient": patient, "persona": persona, "state": np.asarray(state, dtype=np.float32),
            "reward": 0.0, "steps": 0, "losses": [], "entropies": []}


def train_a2c(cfg, agent=None, log_history=True, verbose=True):
    """Trains an A2C agent with the given config. Several environments run at the same time. After `n_steps` steps of all of them
    the agent is updated once with these steps. """

    train_cfg = cfg["training"]
    n_episodes = train_cfg["n_episodes"]
    n_envs = train_cfg["n_envs"]
    n_steps = train_cfg["n_steps"]

    if agent is None:
        agent = build_agent(cfg)

    episodes, patient_names, persona_ids, rewards, losses, entropies, steps_taken, terminations = [], [], [], [], [], [], [], []
    logs = []
    start = time.time()

    rollout = RolloutBuffer()
    started = 0
    done_episodes = 0
    last_loss, last_entropy = 0.0, 0.0

    slots = []
    for _ in range(n_envs):
        started += 1
        slots.append(_start_episode(cfg, started))

    while done_episodes < n_episodes:
        for _ in range(n_steps):
            states, actions, step_rewards, next_states, terminated_flags, done_flags = [], [], [], [], [], []

            for i, slot in enumerate(slots):
                action = agent.select_action(slot["state"])
                next_state, reward, terminated, truncated, _ = slot["env"].step(action)
                next_state = np.asarray(next_state, dtype=np.float32)
                done = terminated or truncated

                states.append(slot["state"])
                actions.append(action)
                step_rewards.append(reward)
                next_states.append(next_state)
                terminated_flags.append(float(terminated))
                done_flags.append(float(done))

                slot["reward"] += reward
                slot["steps"] += 1
                slot["state"] = next_state

                if done:
                    if done_episodes < n_episodes:
                        done_episodes += 1
                        episodes.append(done_episodes)
                        patient_names.append(slot["patient"])
                        persona_ids.append(slot["persona"])
                        rewards.append(float(slot["reward"]))
                        losses.append(float(np.mean(slot["losses"])) if slot["losses"] else last_loss)
                        entropies.append(float(np.mean(slot["entropies"])) if slot["entropies"] else last_entropy)
                        steps_taken.append(slot["steps"])
                        terminations.append(bool(terminated))

                        o = (f"ep {done_episodes:5d}/{n_episodes} | {slot['patient']:<14} | {slot['persona']:<13} | reward {rewards[-1]:8.2f} | "
                             f"loss {losses[-1]:8.4f} | entropy {entropies[-1]:.3f} | steps {slot['steps']:4d} | "
                             f"{time.time() - start:6.0f}s")
                        logs.append(o)
                        if verbose:
                            print(o)

                    slot["env"].close()
                    started += 1
                    slots[i] = _start_episode(cfg, started)

            rollout.push(states, actions, step_rewards, next_states, terminated_flags, done_flags)

        last_loss, last_entropy = agent.optimize_model(rollout.get())
        rollout.reset()
        for slot in slots:
            slot["losses"].append(last_loss)
            slot["entropies"].append(last_entropy)

    for slot in slots:
        slot["env"].close()

    history = {
        "episode": episodes,
        "patient": patient_names,
        "persona": persona_ids,
        "reward": rewards,
        "loss": losses,
        "entropy": entropies,
        "steps": steps_taken,
        "terminated": terminations,
    }

    output_dir = None
    if log_history:
        output_dir = make_output_dir(cfg)
        save_config(cfg, output_dir / "config.yaml")
        agent.savemodel(output_dir / "final.pt")

        with open(output_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        with open(output_dir / "train.log", "w") as f:
            f.write("\n".join(logs) + "\n")

        if verbose:
            print(f"Saved output to {output_dir}")

    return agent, history, output_dir