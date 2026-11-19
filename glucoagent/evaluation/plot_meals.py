import matplotlib.pyplot as plt
import numpy as np

from glucoagent.loggging.metrics import RANGE_LOW
from glucoagent.plotting.style import COLORS, THIN, REF

RESPONSE_HOURS = 4
RESPONSE_GRID = np.arange(0, RESPONSE_HOURS * 60 + 1, 10) / 60    # One point per 10-minute step


def all_meals(results):
    """The meal rows of all patients in one list. `results` is `{patient: {"trace": ..., "meals": ...}}`."""
    meals = []
    for result in results.values():
        meals.extend(result["meals"])
    return meals


def meal_curves(results):
    """Glucose change in the 4 hours after every meal that has the full window.

    Returns:
        changes: array with one row per meal, one column per point of `RESPONSE_GRID` (mg/dL)
        forgot: True for the meals that were not announced
    """
    changes, forgot = [], []
    for result in results.values():
        minutes = np.array(result["trace"]["minute"])
        bg = np.array(result["trace"]["bg"], dtype=float)

        for meal in result["meals"]:
            if not meal["window_complete"]:
                continue
            after = minutes > meal["time"]
            hours_after = np.concatenate([[0], (minutes[after] - meal["time"]) / 60])
            bg_after = np.concatenate([[meal["bg_at_meal"]], bg[after]])
            changes.append(np.interp(RESPONSE_GRID, hours_after, bg_after) - meal["bg_at_meal"])
            forgot.append(bool(meal["forgot"]))
    return np.array(changes), np.array(forgot)


def plot_meal_responses(results):
    """Glucose change in the 4 hours after every meal, one thin line per meal.
    Forgotten meals are purple."""
    changes, forgot = meal_curves(results)

    fig, ax = plt.subplots(figsize=(8, 4))
    for change, was_forgotten in zip(changes, forgot):
        color = COLORS["forgot"] if was_forgotten else COLORS["main"]
        ax.plot(RESPONSE_GRID, change, color=color, linewidth=THIN, alpha=0.4)

    # Legend entries (the meal lines themselves have no label)
    ax.plot([], [], color=COLORS["main"], linewidth=THIN, label="announced meal")
    ax.plot([], [], color=COLORS["forgot"], linewidth=THIN, label="forgotten meal")
    ax.axhline(0, color=COLORS["raw"], linewidth=REF, linestyle="--")
    ax.set(title="Glucose after meals", xlabel="hours after the meal", ylabel="glucose change (mg/dL)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_peak_vs_carbs(results):
    """Highest glucose in the 3 hours after a meal against the carbs eaten. Forgotten meals are purple."""
    meals = [m for m in all_meals(results) if m["window_complete"]]
    carbs = np.array([m["true_carbs_g"] for m in meals])
    peak = np.array([m["peak_bg_3h"] for m in meals])
    forgot = np.array([m["forgot"] for m in meals], dtype=bool)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(carbs[~forgot], peak[~forgot], s=10, color=COLORS["main"], alpha=0.6, label="announced")
    ax.scatter(carbs[forgot], peak[forgot], s=10, color=COLORS["forgot"], alpha=0.6, label="forgotten")
    ax.set(title="Peak glucose after meals", xlabel="carbs eaten (g)", ylabel="peak in 3 h (mg/dL)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_bolus_vs_carbs(results):
    """Insulin given above basal at the meal against the announced carbs. Forgotten meals sit at 0 g."""
    meals = all_meals(results)
    announced = np.array([m["announced_g"] for m in meals])
    bolus = np.array([m["bolus_u"] for m in meals])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(announced, bolus, s=10, color=COLORS["insulin"], alpha=0.6)
    ax.set(title="Bolus for announced carbs", xlabel="announced carbs (g)", ylabel="insulin above basal (U)")
    fig.tight_layout()
    return fig


def plot_late_lows(results):
    """Lowest glucose in the 4 hours after announced and forgotten meals."""
    meals = [m for m in all_meals(results) if m["window_complete"]]
    announced_low = [m["min_bg_4h"] for m in meals if not m["forgot"]]
    forgotten_low = [m["min_bg_4h"] for m in meals if m["forgot"]]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([announced_low, forgotten_low], tick_labels=["announced", "forgotten"])
    ax.axhline(RANGE_LOW, color=COLORS["low"], linewidth=REF, linestyle="--")
    ax.set(title="Lowest glucose after meals", ylabel="lowest in 4 h (mg/dL)")
    fig.tight_layout()
    return fig


def plot_carb_error(results):
    """Announced minus true carbs of the announced meals. This is the persona's counting error, not the policy's."""
    errors = [m["carb_error_g"] for m in all_meals(results) if not m["forgot"]]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(errors, bins=30, color=COLORS["raw"])
    ax.axvline(0, color=COLORS["meal"], linewidth=REF, linestyle="--")
    ax.set(title="Carb counting error", xlabel="announced - true carbs (g)", ylabel="meals")
    fig.tight_layout()
    return fig
