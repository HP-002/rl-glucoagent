import time

import numpy as np

from glucoagent.agents.a2c import A2C
from glucoagent.buffer.rollout_buffer import RolloutBuffer
from glucoagent.loggging.loggger import EpisodeLoggger
from glucoagent.loggging.run import make_run_dir, CsvAppender, TextAppender

from glucoagent.config import save_config
from glucoagent.training.dqn_train import build_environment, action_summary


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
                decay_updates=agent_cfg.get("decay_updates"),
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
    state, info = env.reset()
    return {"env": env, "patient": patient, "episode_loggger": EpisodeLoggger(info),
            "state": np.asarray(state, dtype=np.float32), "losses": [], "entropies": [], "start": time.time()}


def _log_line(row, n_episodes):
    return (f"ep {row['episode']:5d}/{n_episodes} | {row['patient']:<14} | {row['persona']:<13} | "
            f"reward {row['total_reward']:8.2f} | TIR {row['in_range']:5.1f}% | below {row['below']:5.1f}% | "
            f"loss {row['loss_mean']:8.4f} | entropy {row['entropy_mean']:.3f} | steps {row['steps']:4d} | "
            f"{row['elapsed_sec']:6.0f}s")


def train_a2c(cfg, agent=None, log_history=True, verbose=True):
    """Trains an A2C agent with the given config. No evaluation is done here. Several environments run at the same time.
    After `n_steps` steps of all of them the agent is updated once with these steps.

    Args:
        cfg: Config loaded from yaml file.
        agent: Agent to train. A new agent is built if None.
        log_history: Wipes `output_dir/run_name` and writes config.yaml, train_episodes.csv, train.log, and final.pt.
        verbose: Prints a line after every episode.

    Returns:
        agent: Agent being trained.
        history: `{column: [value per episode]}` with the same columns as train_episodes.csv
        run_dir: Run directory for output. `run_dir` is None if `log_history` is False.
    """
    train_cfg = cfg["training"]
    n_episodes = train_cfg["n_episodes"]
    n_envs = train_cfg["n_envs"]
    n_steps = train_cfg["n_steps"]
    action_mode = cfg["env"]["action_mode"]
    seed = cfg.get("seed", 42)

    if agent is None:
        agent = build_agent(cfg)

    run_dir, csv_log, text_log = None, None, None
    if log_history:
        run_dir = make_run_dir(cfg.get("output_dir", "output"), cfg.get("run_name", "a2c"))
        save_config(cfg, run_dir / "config.yaml")
        csv_log = CsvAppender(run_dir / "train_episodes.csv")
        text_log = TextAppender(run_dir / "train.log")

    rows = []
    start = time.time()

    rollout = RolloutBuffer()
    started = 0
    done_episodes = 0
    last_loss, last_entropy = 0.0, 0.0

    slots = []
    for _ in range(n_envs):
        started += 1
        slots.append(_start_episode(cfg, started))
        slots[-1]["episode_number"] = started

    while done_episodes < n_episodes:
        for _ in range(n_steps):
            states, actions, step_rewards, next_states, terminated_flags, done_flags = [], [], [], [], [], []

            for i, slot in enumerate(slots):
                action = agent.select_action(slot["state"])
                next_state, reward, terminated, truncated, info = slot["env"].step(action)
                next_state = np.asarray(next_state, dtype=np.float32)
                done = terminated or truncated
                slot["episode_loggger"].log_step(info)

                states.append(slot["state"])
                actions.append(action)
                step_rewards.append(reward)
                next_states.append(next_state)
                terminated_flags.append(float(terminated))
                done_flags.append(float(done))

                slot["state"] = next_state

                if done:
                    if done_episodes < n_episodes:
                        done_episodes += 1
                        episode_loggger = slot["episode_loggger"]
                        meta = episode_loggger.meta
                        row = {
                            "episode": done_episodes,
                            "patient": slot["patient"],
                            "persona": meta["persona"] if meta["persona"] is not None else "none",
                            "seed": seed + slot["episode_number"],
                            "start_bg": meta["start_bg"],
                            "start_hour": meta["start_hour"],
                            **episode_loggger.metrics(),
                            **action_summary(episode_loggger.trace(), action_mode, agent.n_actions),
                            "loss_mean": float(np.mean(slot["losses"])) if slot["losses"] else last_loss,
                            "entropy_mean": float(np.mean(slot["entropies"])) if slot["entropies"] else last_entropy,
                            "n_updates": agent.update_count,
                            "episode_sec": time.time() - slot["start"],
                            "elapsed_sec": time.time() - start,
                        }
                        rows.append(row)

                        line = _log_line(row, n_episodes)
                        if log_history:
                            csv_log.append(row)
                            text_log.append(line)
                        if verbose:
                            print(line)

                    slot["env"].close()
                    started += 1
                    slots[i] = _start_episode(cfg, started)
                    slots[i]["episode_number"] = started

            rollout.push(states, actions, step_rewards, next_states, terminated_flags, done_flags)

        agent.progress = done_episodes / n_episodes
        last_loss, last_entropy = agent.optimize_model(rollout.get())
        rollout.reset()
        for slot in slots:
            slot["losses"].append(last_loss)
            slot["entropies"].append(last_entropy)

    for slot in slots:
        slot["env"].close()

    history = {}
    if rows:
        for k in rows[0]:
            values = []
            for row in rows:
                values.append(row[k])
            history[k] = values

    if log_history:
        agent.savemodel(run_dir / "final.pt")
        if verbose:
            print(f"Saved output to {run_dir}")

    return agent, history, run_dir
