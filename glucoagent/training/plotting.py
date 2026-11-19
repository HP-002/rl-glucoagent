import numpy as np
import matplotlib.pyplot as plt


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
    """Plots episode reward, loss, epsilon (or entropy if there is no epsilon) and steps per episode.
    Returns the figure so it can be saved."""
    h = history
    episodes = h["episode"]

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))

    ax[0, 0].plot(episodes, h["reward"], alpha=0.3, label="episode")
    ax[0, 0].plot(episodes, _moving_average(h["reward"], window), label=f"{window}-ep avg")
    ax[0, 0].set(title="Reward", xlabel="episode", ylabel="total reward")
    ax[0, 0].legend()

    ax[0, 1].plot(episodes, h["loss"], alpha=0.3)
    ax[0, 1].plot(episodes, _moving_average(h["loss"], window))
    ax[0, 1].set(title="Loss (mean per episode)", xlabel="episode", ylabel="loss", yscale="log")

    if "epsilon" in h:
        ax[1, 0].plot(episodes, h["epsilon"])
        ax[1, 0].set(title="Epsilon", xlabel="episode", ylabel="epsilon", ylim=(0, 1.05))
    else:
        ax[1, 0].plot(episodes, h["entropy"], alpha=0.3)
        ax[1, 0].plot(episodes, _moving_average(h["entropy"], window))
        ax[1, 0].set(title="Policy entropy", xlabel="episode", ylabel="entropy")

    ax[1, 1].plot(episodes, h["steps"], alpha=0.3)
    ax[1, 1].plot(episodes, _moving_average(h["steps"], window))
    ax[1, 1].set(title="Steps per episode (lower = ended early)", xlabel="episode", ylabel="steps")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
