import math

import numpy as np

from glucoagent.env.observation import DECISION_STEP_MIN
from glucoagent.meal.meals import MINUTES_PER_DAY

RANGE_LOW = 70.0
RANGE_HIGH = 180.0
SEVERE_LOW = 54.0       # Clinically significant hypoglycemia
SEVERE_HIGH = 250.0     # Clinically significant hyperglycemia
HYPO_EVENT_STEPS = 2    # Steps below RANGE_LOW in a row that count as one hypo event (20 min)

PEAK_WINDOW_MIN = 180   # Window after a meal for the peak glucose and time above range
LOW_WINDOW_MIN = 240    # Window after a meal for the lowest glucose


def _percent(mask):
    return float(100 * np.mean(mask))


def risk_indices(bg_list):
    """Low and High Blood Glucose Index.

    Args:
        bg: blood glucose values (mg/dL)

    Returns:
        lbgi, hbgi
    """
    bg_list = np.maximum(np.asarray(bg_list, dtype=float), 1.0)   # log needs bg > 0
    f = 1.509 * (np.log(bg_list) ** 1.084 - 5.381)
    r = 10 * f ** 2
    lbgi = float(np.mean(np.where(f < 0, r, 0.0)))
    hbgi = float(np.mean(np.where(f > 0, r, 0.0)))
    return lbgi, hbgi


def count_hypo_events(bg, threshold=RANGE_LOW, min_steps=HYPO_EVENT_STEPS):
    """Returns the number of times glucose stayed below `threshold` for at least `min_steps` steps in a row."""
    events, run = 0, 0
    for low in np.asarray(bg) < threshold:
        run = run + 1 if low else 0
        if run == min_steps:
            events += 1
    return events


def meals_in_trace(trace, meals):
    """Meals eaten during the trace."""
    if not trace["minute"]:
        return []
    end = trace["minute"][-1]
    return [m for m in meals if m["time"] < end]


def meal_summary(meals):
    """Meal aggregates for one episode.

    Args:
        meals: meals that were eaten (see `meals_in_trace`)
    """
    announced = [m for m in meals if m["announced"] > 0]
    errors = [abs(m["announced"] - m["carbs"]) for m in announced]
    return {
        "n_meals": sum(m["name"] != "snack" for m in meals),
        "n_snacks": sum(m["name"] == "snack" for m in meals),
        "n_forgotten": len(meals) - len(announced),
        "true_carbs_g": float(sum(m["carbs"] for m in meals)),
        "announced_carbs_g": float(sum(m["announced"] for m in meals)),
        "mean_abs_carb_error_g": float(np.mean(errors)) if errors else math.nan,
    }


def episode_metrics(trace, meals, basal_step_u):
    """Aggregates for one episode. Glucose metrics use the true blood glucose.

    Args:
        trace: columns from `EpisodeLoggger.trace()`
        meals: full meal plan from the reset info
        basal_step_u: basal insulin for one step (U)

    Returns:
        dict of metrics (see LOGGING.md, Step 3).
    """
    steps = len(trace["bg"])
    if steps == 0:
        raise ValueError("episode_metrics needs at least one step")

    bg = np.asarray(trace["bg"], dtype=float)
    doses = np.asarray(trace["dose_u"], dtype=float)
    reasons = [r for r in trace["terminal_reason"] if r is not None]
    lbgi, hbgi = risk_indices(bg)
    days = steps * DECISION_STEP_MIN / MINUTES_PER_DAY

    metrics = {
        # Glucose
        "mean_bg": float(bg.mean()),
        "sd_bg": float(bg.std()),
        "cv_bg": float(100 * bg.std() / bg.mean()),
        "min_bg": float(bg.min()),
        "max_bg": float(bg.max()),
        # Time in ranges (%)
        "in_range": _percent((bg >= RANGE_LOW) & (bg <= RANGE_HIGH)),
        "below": _percent(bg < RANGE_LOW),
        "below_54": _percent(bg < SEVERE_LOW),
        "above": _percent(bg > RANGE_HIGH),
        "above_250": _percent(bg > SEVERE_HIGH),
        # Risk
        "mean_risk": float(np.mean(trace["risk"])),
        "lbgi": lbgi,
        "hbgi": hbgi,
        # Events
        "n_hypo_events": count_hypo_events(bg),
        "terminated": bool(reasons),
        "terminal_reason": reasons[0] if reasons else None,   # First severe event
        "steps": steps,
        # Insulin
        "insulin_u": float(doses.sum()),
        "insulin_u_per_day": float(doses.sum() / days),
        "extra_insulin_u": float(np.maximum(doses - basal_step_u, 0).sum()),
        "basal_step_u": float(basal_step_u),
        # Reward
        "total_reward": float(np.sum(trace["reward"])),
    }
    metrics.update(meal_summary(meals_in_trace(trace, meals)))
    return metrics


def _window(minutes, bg, start, length):
    """BG values of the steps that end in (start, start + length]."""
    return bg[(minutes > start) & (minutes <= start + length)]


def meal_table(trace, meals, basal_step_u, initial_bg):
    """One row per eaten meal joining the meal plan with the trace.

    Args:
        trace: columns from `EpisodeLoggger.trace()`
        meals: full meal plan from the reset info
        basal_step_u: basal insulin for one step (U)
        initial_bg: blood glucose at reset (start of the first step)

    Returns:
        list of row dicts.
    """
    minutes = np.asarray(trace["minute"])
    bg = np.asarray(trace["bg"], dtype=float)
    doses = np.asarray(trace["dose_u"], dtype=float)

    rows = []
    for meal in meals_in_trace(trace, meals):
        t = meal["time"]
        i = int(np.searchsorted(minutes, t, side="right"))
        forgot = meal["announced"] == 0
        peak_window = _window(minutes, bg, t, PEAK_WINDOW_MIN)
        low_window = _window(minutes, bg, t, LOW_WINDOW_MIN)

        rows.append({
            "time": t,
            "day": t // MINUTES_PER_DAY,
            "clock": f"{(t % MINUTES_PER_DAY) // 60:02d}:{t % 60:02d}",
            "name": meal["name"],
            "foods": "; ".join(meal.get("foods", [])),
            "true_carbs_g": meal["carbs"],
            "announced_g": meal["announced"],
            "forgot": forgot,
            "carb_error_g": math.nan if forgot else meal["announced"] - meal["carbs"],
            "bolus_u": float(doses[i] - basal_step_u),  # Dose above basal (negative if less than basal)
            "bg_at_meal": float(bg[i - 1]) if i > 0 else float(initial_bg),
            "peak_bg_3h": float(peak_window.max()) if peak_window.size else math.nan,
            "min_bg_4h": float(low_window.min()) if low_window.size else math.nan,
            "min_above_180_3h": int(np.sum(peak_window > RANGE_HIGH)) * DECISION_STEP_MIN,
            "window_complete": bool(minutes[-1] >= t + LOW_WINDOW_MIN),
        })
    return rows
