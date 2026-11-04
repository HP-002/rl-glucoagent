import matplotlib.pyplot as plt
import numpy as np

RANGE_LOW = 70.0
RANGE_HIGH = 180.0

COLORS = {
    "bg": "#1f77b4",
    "range": "#2ca02c",
    "low": "#d62728",
    "high": "#ff9e0b",
    "meal": "#555555",
}


def plot_glucose_trace(trace, title=None, colors=COLORS):
    hours = np.array(trace["minutes"]) / 60
    bg = np.array(trace["bg"])
    doses = np.array(trace["doses"])
    carbs = np.array(trace["carbs"])

    fig, (ax_bg, ax_dose) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]},)

    ax_bg.axhspan(RANGE_LOW, RANGE_HIGH, color=colors["range"], alpha=0.15, label="70-180 mg/dL",)
    ax_bg.plot(hours, bg, color=colors["bg"])
    ax_bg.set_ylabel("Blood glucose (mg/dL)")
    ax_bg.legend(loc="upper right")

    ax_dose.bar(hours, doses, width=10 / 60, color=colors["bg"])
    ax_dose.set_ylabel("Insulin (U)")
    ax_dose.set_xlabel("Hours")

    for h, g in zip(hours[carbs > 0], carbs[carbs > 0]):
        ax_bg.axvline(h, color=colors["meal"], linestyle=":")
        ax_bg.text(h, ax_bg.get_ylim()[1], f"{g:.0f} g",ha="center",va="bottom", fontsize=8,)
        ax_dose.axvline(h, color=colors["meal"], linestyle=":")

    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_time_in_range(results, title=None, colors=COLORS):
    names = list(results)

    
    below = np.array([results[n]["below"] for n in names])
    in_range = np.array([results[n]["in_range"] for n in names])
    above = np.array([results[n]["above"] for n in names])

    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(names))

    ax.bar(x, below, color=colors["low"], label="below 70")
    ax.bar(x, in_range, bottom=below, color=colors["range"], label="70-180")
    ax.bar(x, above, bottom=below + in_range, color=colors["high"], label="above 180",)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_ylabel("Time (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

    if title is not None:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_training_curves(rewards, losses, epsilons, title=None, colors=COLORS):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    axes[0].plot(rewards, color=colors["bg"])
    axes[0].set(title="Reward per episode", xlabel="Episode", ylabel="Total reward")

    axes[1].plot(losses, color=colors["bg"])
    axes[1].set(title="Loss per episode", xlabel="Episode", ylabel="Mean loss")

    axes[2].plot(epsilons, color=colors["bg"])
    axes[2].set(title="Exploration rate", xlabel="Episode", ylabel="Epsilon")

    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
