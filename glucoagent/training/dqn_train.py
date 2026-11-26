import math
import time

import numpy as np

from glucoagent.env.patient_env import PatientEnv
from glucoagent.agents.dqn import DQN
from glucoagent.loggging.loggger import EpisodeLoggger
from glucoagent.loggging.run import make_run_dir, CsvAppender, TextAppender
from glucoagent.patients.persona import resolve_persona, PERSONA_SEED

from glucoagent.config import save_config

UPDATE_STATS = ["loss", "q_mean", "td_abs_mean", "grad_norm"]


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
                epsilon_decay_rate=agent_cfg["epsilon_decay_rate"],
                optimizer=agent_cfg["optimizer"],
                loss=agent_cfg["loss"],
                agent_seed=seed,
                buffer_seed=seed,
                is_double=agent_cfg.get("is_double", False))
    return agent


def train_one_episode(env, agent):
    """Trains for one training episode using the env and agent.
    
    Args:
        env: Environment to train on.
        agent: Agent to train.
    Returns:
        episode_loggger: `EpisodeLoggger` with every step of the episode.
        update_stats: list of the stat dicts
    """
    state, info = env.reset()
    state = np.asarray(state, dtype=np.float32)
    episode_loggger = EpisodeLoggger(info)
    update_stats = []

    done = False
    while not done:
        action = agent.select_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)
        next_state = np.asarray(next_state, dtype=np.float32)
        episode_loggger.log_step(info)

        agent.memory.push(state, action, next_state, float(reward), bool(terminated))

        stats = agent.optimize_model()
        if stats is not None:
            update_stats.append(stats)

        state = next_state
        done = terminated or truncated

    return episode_loggger, update_stats


def action_summary(trace, action_mode, n_actions=None):
    """Agent actions in one episode.

    Returns:
        Based on `action_mode`:
         - discrete: `{"act_0": count, ..., "act_n": count}`
         - continuous: `{"dose_mean", "dose_max", "n_clipped"}`
    """
    if action_mode == "discrete":
        counts = np.bincount(np.asarray(trace["action"], dtype=int), minlength=n_actions)
        return {f"act_{i}": int(c) for i, c in enumerate(counts)}

    doses = np.asarray(trace["dose_u"], dtype=float)
    return {"dose_mean": float(doses.mean()), "dose_max": float(doses.max()), "n_clipped": int(np.sum(trace["clipped"]))}


def agent_summary(agent, update_stats):
    """Mean of each update stat over the episode and the agent counters."""
    summary = {}
    for key in UPDATE_STATS:
        values = [s[key] for s in update_stats]
        column = key if key.endswith("_mean") else f"{key}_mean"
        summary[column] = float(np.mean(values)) if values else math.nan
    summary.update({
        "n_updates": len(update_stats),
        "epsilon": float(agent.epsilon),
        "steps_done": agent.steps_done,
        "buffer_size": len(agent.memory),
        "target_syncs": agent.target_syncs,
    })
    return summary


def _log_line(row, n_episodes):
    return (f"ep {row['episode']:5d}/{n_episodes} | {row['patient']:<14} | {row['persona']:<13} | "
            f"reward {row['total_reward']:8.2f} | TIR {row['in_range']:5.1f}% | below {row['below']:5.1f}% | "
            f"loss {row['loss_mean']:8.4f} | eps {row['epsilon']:.3f} | steps {row['steps']:4d} | "
            f"{row['elapsed_sec']:6.0f}s")


def train_dqn(cfg, agent=None, log_history=True, verbose=True):
    """Trains a DQN agent with the given config. No evaluation is done here.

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
    seed = cfg.get("seed", 42)
    patients = train_cfg["train_patients"]
    n_episodes = train_cfg["n_episodes"]
    action_mode = cfg["env"]["action_mode"]

    if agent is None:
        agent = build_agent(cfg)

    run_dir, csv_log, text_log = None, None, None
    if log_history:
        run_dir = make_run_dir(cfg.get("output_dir", "output"), cfg.get("run_name", "dqn"))
        save_config(cfg, run_dir / "config.yaml")
        csv_log = CsvAppender(run_dir / "train_episodes.csv")
        text_log = TextAppender(run_dir / "train.log")

    rows = []
    start = time.time()

    for episode in range(1, n_episodes + 1):
        episode_start = time.time()
        patient = patients[(episode - 1) % len(patients)]

        # New seed each episode so meals and starting glucose are different
        env = build_environment(cfg, patient, seed + episode)
        episode_loggger, update_stats = train_one_episode(env, agent)
        env.close()

        meta = episode_loggger.meta
        row = {
            "episode": episode,
            "patient": patient,
            "persona": meta["persona"] if meta["persona"] is not None else "none",
            "seed": seed + episode,
            "start_bg": meta["start_bg"],
            "start_hour": meta["start_hour"],
            **episode_loggger.metrics(),
            **action_summary(episode_loggger.trace(), action_mode, agent.n_actions),
            **agent_summary(agent, update_stats),
            "episode_sec": time.time() - episode_start,
            "elapsed_sec": time.time() - start,
        }
        rows.append(row)

        line = _log_line(row, n_episodes)
        if log_history:
            csv_log.append(row)
            text_log.append(line)
        if verbose:
            print(line)
        
        agent.update_epsilon()

    history = {k: [row[k] for row in rows] for k in rows[0]} if rows else {}

    if log_history:
        agent.savemodel(run_dir / "final.pt")
        if verbose:
            print(f"Saved output to {run_dir}")

    return agent, history, run_dir
