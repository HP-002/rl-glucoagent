import matplotlib.pyplot as plt
import numpy as np

from glucoagent.evaluation.plot_meals import meal_curves, RESPONSE_GRID
from glucoagent.loggging.metrics import RANGE_LOW, RANGE_HIGH
from glucoagent.plotting.style import COLORS, LINE, REF


def plot_tir_scatter(bb_results, agent_results, agent_name="DQN"):
    """Time in range of every patient. Points above the diagonal are better with the agent."""
    names = list(bb_results)
    bb = [bb_results[n]["in_range"] for n in names]
    agent = [agent_results[n]["in_range"] for n in names]

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 100], [0, 100], color=COLORS["raw"], linewidth=REF, linestyle="--")
    ax.scatter(bb, agent, s=10, color=COLORS["main"])
    ax.set(title="Time in range (70-180)", xlabel="basal-bolus (%)", ylabel=f"{agent_name} (%)", xlim=(0, 100), ylim=(0, 100))
    fig.tight_layout()
    return fig


def plot_below_scatter(bb_results, agent_results, agent_name="DQN"):
    """Time below 70 of every patient. Points below the diagonal are safer with the agent."""
    names = list(bb_results)
    bb = [bb_results[n]["below"] for n in names]
    agent = [agent_results[n]["below"] for n in names]
    top = max(max(bb), max(agent), 1) * 1.1

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, top], [0, top], color=COLORS["raw"], linewidth=REF, linestyle="--")
    ax.scatter(bb, agent, s=10, color=COLORS["low"])
    ax.set(title="Time below 70", xlabel="basal-bolus (%)", ylabel=f"{agent_name} (%)", xlim=(0, top), ylim=(0, top))
    fig.tight_layout()
    return fig


def plot_summary_bars(bb_summary, agent_summary, agent_name="DQN"):
    """Average time in each range over all patients, basal-bolus and the agent side by side."""
    keys = ["in_range", "below", "below_54", "above"]
    labels = ["70-180", "below 70", "below 54", "above 180"]
    x = np.arange(len(keys))
    width = 0.38

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(x - width / 2, [bb_summary[k] for k in keys], width, color=COLORS["bb"], label="basal-bolus")
    ax.bar(x + width / 2, [agent_summary[k] for k in keys], width, color=COLORS["dqn"], label=agent_name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set(title="Average time in range", ylabel="time (%)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_traces_overlay(bb_trace, agent_trace, agent_name="DQN", title=None):
    """Glucose of basal-bolus and the agent on the same patient in one plot."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axhspan(RANGE_LOW, RANGE_HIGH, color=COLORS["range"], alpha=0.15)
    ax.plot(np.array(bb_trace["minute"]) / 60, bb_trace["bg"], color=COLORS["bb"], linewidth=LINE, label="basal-bolus")
    ax.plot(np.array(agent_trace["minute"]) / 60, agent_trace["bg"], color=COLORS["dqn"], linewidth=LINE, label=agent_name)
    ax.set(title=title, xlabel="time (h)", ylabel="glucose (mg/dL)")
    ax.legend()
    fig.tight_layout()
    return fig


def _daily_profile(results):
    """Median, 25th and 75th percentile of glucose for every time of day over all days and patients."""
    minute_of_day, bg = [], []
    for result in results.values():
        minute_of_day.extend(np.array(result["trace"]["minute"]) % (24 * 60))
        bg.extend(result["trace"]["bg"])
    minute_of_day = np.array(minute_of_day)
    bg = np.array(bg, dtype=float)

    times = np.unique(minute_of_day)
    low = np.array([np.percentile(bg[minute_of_day == t], 25) for t in times])
    median = np.array([np.percentile(bg[minute_of_day == t], 50) for t in times])
    high = np.array([np.percentile(bg[minute_of_day == t], 75) for t in times])
    return times / 60, low, median, high


def plot_daily_profile(bb_results, agent_results, agent_name="DQN"):
    """Median glucose by time of day over all days and patients, with the 25-75 % band."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axhspan(RANGE_LOW, RANGE_HIGH, color=COLORS["range"], alpha=0.1)

    hours, low, median, high = _daily_profile(bb_results)
    ax.fill_between(hours, low, high, color=COLORS["bb"], alpha=0.15)
    ax.plot(hours, median, color=COLORS["bb"], linewidth=LINE, label="basal-bolus")

    hours, low, median, high = _daily_profile(agent_results)
    ax.fill_between(hours, low, high, color=COLORS["dqn"], alpha=0.15)
    ax.plot(hours, median, color=COLORS["dqn"], linewidth=LINE, label=agent_name)

    ax.set(title="Daily glucose profile", xlabel="time of day (h)", ylabel="glucose (mg/dL)", xlim=(0, 24))
    ax.legend()
    fig.tight_layout()
    return fig


def plot_meal_response_comparison(bb_results, agent_results, agent_name="DQN"):
    """Mean glucose change after announced (left) and forgotten (right) meals for both policies."""
    fig, (ax_announced, ax_forgot) = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)

    for results, color, label in [(bb_results, COLORS["bb"], "basal-bolus"), (agent_results, COLORS["dqn"], agent_name)]:
        changes, forgot = meal_curves(results)
        ax_announced.plot(RESPONSE_GRID, changes[~forgot].mean(axis=0), color=color, linewidth=LINE, label=label)
        ax_forgot.plot(RESPONSE_GRID, changes[forgot].mean(axis=0), color=color, linewidth=LINE, label=label)

    ax_announced.set(title="Announced meals", xlabel="hours after the meal", ylabel="mean glucose change (mg/dL)")
    ax_forgot.set(title="Forgotten meals", xlabel="hours after the meal")
    ax_announced.legend()
    fig.tight_layout()
    return fig
