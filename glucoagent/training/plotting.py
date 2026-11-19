import numpy as np
import matplotlib.pyplot as plt

from glucoagent.plotting.style import COLORS, LINE, THIN, REF, moving_average


def _moving_average(x, window):
    x = np.asarray(x, dtype=float)
    if window <= 1 or len(x) < window:
        return x
    out = np.full_like(x, np.nan)
    for i in range(window - 1, len(x)):
        chunk = x[i - window + 1:i + 1]
        if not np.all(np.isnan(chunk)):
            out[i] = np.nanmean(chunk)
    return out


def plot_training(history, window=10, title=None):
    """Plots episode reward, loss, epsilon and steps per episode.
    Returns the figure so it can be saved."""
    h = history
    episodes = h["episode"]

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))

    ax[0, 0].plot(episodes, h["total_reward"], alpha=0.3, label="episode")
    ax[0, 0].plot(episodes, _moving_average(h["total_reward"], window), label=f"{window}-ep avg")
    ax[0, 0].set(title="Reward", xlabel="episode", ylabel="total reward")
    ax[0, 0].legend()

    ax[0, 1].plot(episodes, h["loss_mean"], alpha=0.3)
    ax[0, 1].plot(episodes, _moving_average(h["loss_mean"], window))
    ax[0, 1].set(title="Loss (mean per episode)", xlabel="episode", ylabel="loss", yscale="log")

    ax[1, 0].plot(episodes, h["epsilon"])
    ax[1, 0].set(title="Epsilon", xlabel="episode", ylabel="epsilon", ylim=(0, 1.05))

    ax[1, 1].plot(episodes, h["steps"], alpha=0.3)
    ax[1, 1].plot(episodes, _moving_average(h["steps"], window))
    ax[1, 1].set(title="Steps per episode (lower = ended early)", xlabel="episode", ylabel="steps")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_reward(history, window=20):
    """Total reward of every episode with a moving average."""
    episodes = history["episode"]
    reward = history["total_reward"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, reward, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(reward, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="Total reward", xlabel="episode", ylabel="reward")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_loss(history, window=20):
    """Mean loss per episode with a moving average."""
    episodes = history["episode"]
    loss = history["loss_mean"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, loss, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(loss, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="Loss", xlabel="episode", ylabel="loss", yscale="log")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_q_mean(history, window=20):
    """Mean Q value per episode. It should stay between the dotted lines (max return with gamma 0.99)."""
    episodes = history["episode"]
    q_mean = history["q_mean"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, q_mean, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(q_mean, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.axhline(100, color=COLORS["raw"], linewidth=REF, linestyle=":")
    ax.axhline(-100, color=COLORS["raw"], linewidth=REF, linestyle=":")
    ax.set(title="Mean Q value", xlabel="episode", ylabel="Q")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_epsilon(history):
    """Exploration rate of every episode, to read the other plots against."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(history["episode"], history["epsilon"], color=COLORS["main"], linewidth=LINE)
    ax.set(title="Epsilon", xlabel="episode", ylabel="epsilon", ylim=(0, 1.05))
    fig.tight_layout()
    return fig


def plot_steps(history, window=20):
    """Steps per episode. Fewer steps means the episode ended early because of a severe low or high."""
    episodes = history["episode"]
    steps = history["steps"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, steps, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(steps, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="Steps per episode", xlabel="episode", ylabel="steps")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_train_ranges(history, window=20):
    """Percent of time below, in and above the target range (moving average over episodes)."""
    episodes = history["episode"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, moving_average(history["in_range"], window), color=COLORS["range"], linewidth=LINE, label="70-180")
    ax.plot(episodes, moving_average(history["below"], window), color=COLORS["low"], linewidth=LINE, label="below 70")
    ax.plot(episodes, moving_average(history["above"], window), color=COLORS["high"], linewidth=LINE, label="above 180")
    ax.set(title="Time in ranges during training", xlabel="episode", ylabel="time (%)", ylim=(0, 100))
    ax.legend()
    fig.tight_layout()
    return fig


def plot_td_error(history, window=20):
    """Mean absolute TD error per episode, the size of the learning signal."""
    episodes = history["episode"]
    td_error = history["td_abs_mean"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, td_error, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(td_error, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="TD error", xlabel="episode", ylabel="mean |TD error|", yscale="log")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_grad_norm(history, window=20):
    """Mean gradient norm per episode. Spikes mean unstable training."""
    episodes = history["episode"]
    grad_norm = history["grad_norm_mean"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, grad_norm, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(grad_norm, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="Gradient norm", xlabel="episode", ylabel="gradient norm", yscale="log")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_terminal_reasons(history, block=50):
    """How the episodes ended, counted in blocks of `block` episodes: severe low, severe high or no severe event."""
    reasons = np.array([r if r is not None else "none" for r in history["terminal_reason"]])
    n_blocks = int(np.ceil(len(reasons) / block))
    block_numbers = np.arange(n_blocks)

    hypo = np.array([np.sum(reasons[i * block:(i + 1) * block] == "hypo") for i in block_numbers])
    hyper = np.array([np.sum(reasons[i * block:(i + 1) * block] == "hyper") for i in block_numbers])
    none = np.array([np.sum(reasons[i * block:(i + 1) * block] == "none") for i in block_numbers])

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(block_numbers, hypo, color=COLORS["low"], label="severe low")
    ax.bar(block_numbers, hyper, bottom=hypo, color=COLORS["high"], label="severe high")
    ax.bar(block_numbers, none, bottom=hypo + hyper, color=COLORS["range"], label="no severe event")
    labeled = block_numbers[::max(1, n_blocks // 10)]    # At most about 10 labels so they do not overlap
    ax.set_xticks(labeled)
    ax.set_xticklabels([f"{i * block + 1}-{(i + 1) * block}" for i in labeled], fontsize=7)
    ax.set(title="How episodes ended", xlabel="episodes", ylabel="number of episodes")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def plot_actions(history, block=50):
    """Share of every dose level the agent picked, in blocks of `block` episodes. One color dominating means the policy collapsed."""
    action_columns = [key for key in history if key.startswith("act_")]
    counts = np.array([history[key] for key in action_columns], dtype=float)    # one row per action
    n_blocks = int(np.ceil(counts.shape[1] / block))
    block_numbers = np.arange(n_blocks)

    block_counts = np.array([counts[:, i * block:(i + 1) * block].sum(axis=1) for i in block_numbers]).T
    share = block_counts / block_counts.sum(axis=0)

    fig, ax = plt.subplots(figsize=(8, 3))
    bottom = np.zeros(n_blocks)
    colors = plt.cm.viridis(np.linspace(0, 1, len(action_columns)))
    for i in range(len(action_columns)):
        ax.bar(block_numbers, share[i], bottom=bottom, color=colors[i], label=f"action {i}")
        bottom = bottom + share[i]
    labeled = block_numbers[::max(1, n_blocks // 10)]    # At most about 10 labels so they do not overlap
    ax.set_xticks(labeled)
    ax.set_xticklabels([f"{i * block + 1}-{(i + 1) * block}" for i in labeled], fontsize=7)
    ax.set(title="Actions taken", xlabel="episodes", ylabel="share of steps")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    fig.tight_layout()
    return fig


def plot_insulin_per_day(history, window=20):
    """Total insulin per day for every episode with a moving average."""
    episodes = history["episode"]
    insulin = history["insulin_u_per_day"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, insulin, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(insulin, window), color=COLORS["insulin"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="Insulin per day", xlabel="episode", ylabel="insulin (U/day)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_reward_per_patient(history):
    """Total reward of the episodes of every patient (one thin line each), to spot a patient that drags the average down."""
    episodes = np.array(history["episode"])
    reward = np.array(history["total_reward"], dtype=float)
    patients = np.array(history["patient"])

    fig, ax = plt.subplots(figsize=(8, 3))
    for patient in np.unique(patients):
        mine = patients == patient
        ax.plot(episodes[mine], reward[mine], color=COLORS["main"], linewidth=THIN, alpha=0.6)
    ax.set(title="Reward per patient (one line each)", xlabel="episode", ylabel="total reward")
    fig.tight_layout()
    return fig


def plot_entropy(history, window=20):
    """Policy entropy per episode. It falls as the policy becomes more certain. A value near 0 early means it collapsed to one dose."""
    episodes = history["episode"]
    entropy = history["entropy_mean"]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(episodes, entropy, color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="episode")
    ax.plot(episodes, moving_average(entropy, window), color=COLORS["main"], linewidth=LINE, label=f"{window}-ep avg")
    ax.set(title="Policy entropy", xlabel="episode", ylabel="entropy")
    ax.legend()
    fig.tight_layout()
    return fig
