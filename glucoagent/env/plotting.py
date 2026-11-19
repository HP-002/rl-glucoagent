import matplotlib.pyplot as plt
import numpy as np

from glucoagent.loggging.metrics import RANGE_LOW, RANGE_HIGH, SEVERE_LOW, SEVERE_HIGH
from glucoagent.plotting.style import COLORS, LINE, THIN, REF


def plot_glucose(ax, trace, meals):
    """Draws true glucose (blue), CGM reading (faint), the 70-180 band and the meals on `ax`.
    Announced meals are grey with the announced grams, forgotten meals are purple with the carbs eaten."""
    hours = np.array(trace["minute"]) / 60

    ax.axhspan(RANGE_LOW, RANGE_HIGH, color=COLORS["range"], alpha=0.15, label="70-180 mg/dL")
    ax.axhline(SEVERE_LOW, color=COLORS["very_low"], linewidth=REF, linestyle=":")
    ax.axhline(SEVERE_HIGH, color=COLORS["very_high"], linewidth=REF, linestyle=":")
    ax.plot(hours, trace["cgm"], color=COLORS["raw"], linewidth=THIN, alpha=0.4, label="CGM")
    ax.plot(hours, trace["bg"], color=COLORS["main"], linewidth=LINE, label="glucose")

    for meal in meals:
        meal_hour = meal["time"] / 60
        if meal["forgot"]:
            ax.axvline(meal_hour, color=COLORS["forgot"], linewidth=REF, linestyle=":")
            ax.text(meal_hour, 1.0, f"forgot {meal['true_carbs_g']:.0f} g", color=COLORS["forgot"],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        else:
            ax.axvline(meal_hour, color=COLORS["meal"], linewidth=REF, linestyle=":")
            ax.text(meal_hour, 1.0, f"{meal['announced_g']:.0f} g", color=COLORS["meal"],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("glucose (mg/dL)")
    ax.legend(loc="upper right", fontsize=7)


def plot_insulin(ax, trace, basal_step_u=None):
    """Draws the insulin dose of every step as thin bars on `ax`. The dashed line is the basal dose of one step."""
    hours = np.array(trace["minute"]) / 60

    ax.bar(hours, trace["dose_u"], width=10 / 60, color=COLORS["insulin"])
    if basal_step_u is not None:
        ax.axhline(basal_step_u, color=COLORS["raw"], linewidth=REF, linestyle="--", label="basal")
        ax.legend(loc="upper right", fontsize=7)
    ax.set_ylabel("insulin (U)")


def plot_iob_cob(ax, trace):
    """Draws insulin on board (U) and carbs on board (g), what the policy saw, on `ax`."""
    hours = np.array(trace["minute"]) / 60

    ax.plot(hours, trace["iob"], color=COLORS["insulin"], linewidth=LINE, label="IOB (U)")
    ax.plot(hours, trace["cob"], color=COLORS["meal"], linewidth=LINE, label="COB (g)")
    ax.set_ylabel("IOB (U) / COB (g)")
    ax.legend(loc="upper right", fontsize=7)


def select_day(trace, meals, day):
    """The trace and the meals of one day (day 0 is the first day), for a zoomed plot."""
    minutes = np.array(trace["minute"])
    in_day = (minutes > day * 24 * 60) & (minutes <= (day + 1) * 24 * 60)

    day_trace = {column: list(np.array(values)[in_day]) for column, values in trace.items()}
    day_meals = [meal for meal in meals if meal["day"] == day]
    return day_trace, day_meals


def plot_episode(trace, meals, title=None, basal_step_u=None):
    """One evaluation episode: glucose with meals on top, then the insulin doses, then IOB and COB."""
    fig, (ax_bg, ax_dose, ax_on_board) = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True,
                                                      gridspec_kw={"height_ratios": [3, 1, 1]})

    plot_glucose(ax_bg, trace, meals)
    plot_insulin(ax_dose, trace, basal_step_u)
    plot_iob_cob(ax_on_board, trace)
    ax_on_board.set_xlabel("time (h)")

    if title is not None:
        ax_bg.set_title(title, pad=18)
    fig.tight_layout()
    return fig


def plot_time_in_range(results, title=None):
    """Stacked bars of the five glucose ranges for every patient.
    `results` is `{patient: metrics}` as returned by `evaluate_agent`."""
    names = list(results)
    x = np.arange(len(names))

    below_54 = np.array([results[n]["below_54"] for n in names])
    below_70 = np.array([results[n]["below"] for n in names]) - below_54     # 54-70 only
    in_range = np.array([results[n]["in_range"] for n in names])
    above_250 = np.array([results[n]["above_250"] for n in names])
    above_180 = np.array([results[n]["above"] for n in names]) - above_250   # 180-250 only

    fig, ax = plt.subplots(figsize=(11, 4))
    bottom = np.zeros(len(names))
    for values, color, label in [(below_54, COLORS["very_low"], "below 54"),
                                 (below_70, COLORS["low"], "54-70"),
                                 (in_range, COLORS["range"], "70-180"),
                                 (above_180, COLORS["high"], "180-250"),
                                 (above_250, COLORS["very_high"], "above 250")]:
        ax.bar(x, values, bottom=bottom, color=color, label=label)
        bottom = bottom + values

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set(title=title, ylabel="time (%)", ylim=(0, 100))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def plot_risk_reward(trace, title=None):
    """Risk and reward of every step, to see where the agent loses reward."""
    hours = np.array(trace["minute"]) / 60

    fig, (ax_risk, ax_reward) = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
    ax_risk.plot(hours, trace["risk"], color=COLORS["low"], linewidth=LINE)
    ax_risk.set_ylabel("risk")
    ax_reward.plot(hours, trace["reward"], color=COLORS["main"], linewidth=LINE)
    ax_reward.set(xlabel="time (h)", ylabel="reward")

    if title is not None:
        ax_risk.set_title(title)
    fig.tight_layout()
    return fig


def plot_cgm_noise(trace, title=None):
    """CGM noise (CGM minus true glucose) over time and as a histogram. A check of the sensor model."""
    hours = np.array(trace["minute"]) / 60

    fig, (ax_time, ax_hist) = plt.subplots(1, 2, figsize=(10, 3), gridspec_kw={"width_ratios": [3, 1]})
    ax_time.plot(hours, trace["cgm_noise"], color=COLORS["raw"], linewidth=THIN)
    ax_time.set(xlabel="time (h)", ylabel="CGM noise (mg/dL)")
    ax_hist.hist(trace["cgm_noise"], bins=30, color=COLORS["raw"])
    ax_hist.set(xlabel="CGM noise (mg/dL)", ylabel="steps")

    if title is not None:
        ax_time.set_title(title)
    fig.tight_layout()
    return fig


# Age groups in the order they are shown
AGE_GROUPS = ["adolescent", "adult", "child"]


def age_group(patient_name):
    """Age group of a patient name like "adult#001"."""
    return patient_name.split("#")[0]


def plot_mean_bg_cv(results, title=None):
    """Mean glucose (top) and coefficient of variation (bottom) of every patient.
    A CV above 36 % means unstable glucose."""
    names = list(results)
    x = np.arange(len(names))

    fig, (ax_mean, ax_cv) = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax_mean.axhspan(RANGE_LOW, RANGE_HIGH, color=COLORS["range"], alpha=0.15)
    ax_mean.bar(x, [results[n]["mean_bg"] for n in names], color=COLORS["main"])
    ax_mean.set_ylabel("mean glucose (mg/dL)")

    ax_cv.bar(x, [results[n]["cv_bg"] for n in names], color=COLORS["main"])
    ax_cv.axhline(36, color=COLORS["low"], linewidth=REF, linestyle="--")
    ax_cv.set_ylabel("CV (%)")
    ax_cv.set_xticks(x)
    ax_cv.set_xticklabels(names, rotation=90, fontsize=8)

    if title is not None:
        ax_mean.set_title(title)
    fig.tight_layout()
    return fig


def plot_lbgi_hbgi(results, title=None):
    """Low against high blood glucose risk, one point per patient."""
    lbgi = [r["lbgi"] for r in results.values()]
    hbgi = [r["hbgi"] for r in results.values()]

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(lbgi, hbgi, s=10, color=COLORS["main"])
    ax.set(title=title, xlabel="LBGI (low risk)", ylabel="HBGI (high risk)")
    fig.tight_layout()
    return fig


def plot_insulin_per_patient(results, title=None):
    """Total insulin per day of every patient."""
    names = list(results)

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.bar(np.arange(len(names)), [results[n]["insulin_u_per_day"] for n in names], color=COLORS["insulin"])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set(title=title, ylabel="insulin (U/day)")
    fig.tight_layout()
    return fig


def plot_by_age_group(results, title=None):
    """Time in range of the patients of each age group as box plots."""
    groups = [g for g in AGE_GROUPS if any(age_group(n) == g for n in results)]    # Only the groups that are in the results
    in_range = {group: [] for group in groups}
    for name, result in results.items():
        in_range[age_group(name)].append(result["in_range"])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([in_range[group] for group in groups], tick_labels=groups)
    ax.set(title=title, ylabel="time in range 70-180 (%)", ylim=(0, 100))
    fig.tight_layout()
    return fig


def plot_severe_events(results, title=None):
    """Number of patients per age group whose episode had a severe low or severe high."""
    groups = [g for g in AGE_GROUPS if any(age_group(n) == g for n in results)]    # Only the groups that are in the results
    x = np.arange(len(groups))
    hypo, hyper = [], []
    for group in groups:
        reasons = [r["terminal_reason"] for name, r in results.items() if age_group(name) == group]
        hypo.append(reasons.count("hypo"))
        hyper.append(reasons.count("hyper"))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(x, hypo, color=COLORS["low"], label="severe low")
    ax.bar(x, hyper, bottom=hypo, color=COLORS["high"], label="severe high")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set(title=title, ylabel="patients")
    ax.legend()
    fig.tight_layout()
    return fig
