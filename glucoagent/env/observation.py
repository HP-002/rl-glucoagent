import math
import numpy as np

from gymnasium import spaces

from glucoagent.meal.meals import MINUTES_PER_DAY

CGM_SAMPLE_MIN = 5         # Minutes between CGM readings
DECISION_STEP_MIN = 10     # Minutes between agent decisions
HISTORY_MIN = 120          # Look back 2 hours

CGM_HISTORY = HISTORY_MIN // CGM_SAMPLE_MIN          # 24 readings
INSULIN_HISTORY = HISTORY_MIN // DECISION_STEP_MIN   # 12 doses

MAX_MINUTES_SINCE_MEAL = 360      # Maximum minutes since last meal

CGM_CENTER = 140.0
CGM_SCALE = 100.0 
TREND_WINDOW_MIN = 15 # Slope is measured over this many minutes
TREND_SCALE = 2.0
BASAL_HOURS_SCALE = 10.0

OBSERVATION_LIMIT = 10.0 # For clipping

LAYOUT = [
    ("cgm_hist", CGM_HISTORY),      # Glucose monitor history
    ("cgm_trend", 2),               # Last two slopes/change/derivatives of cgm
    ("ins_hist", INSULIN_HISTORY),  # Insulin history
    ("iob", 1),                     # Insulin currently in effect (estimated)
    ("carbs_now", 1),               # Current intake of carbohydrates (announced)
    ("cob", 1),                     # Carbohydrates in effect in the body
    ("since_meal", 1),              # Time since last meal
    ("last_meal", 1),               # Carbohydrates in last meal
    ("time_of_day", 2),             # Current time of the day (sin, cos)
]


def make_slices(layout=LAYOUT):
    """Helper function to create `{name: slice}` so one can read `obs[SLICES["iob"]]` with the total size."""
    slices, i = {}, 0
    for name, size in layout:
        slices[name] = slice(i, i + size)
        i += size
    return slices, i


SLICES, OBS_SIZE = make_slices()


def make_observation_space():
    return spaces.Box(-OBSERVATION_LIMIT, OBSERVATION_LIMIT, shape=(OBS_SIZE,), dtype=np.float32)


def build_obs(cgm_hist, 
              ins_hist, 
              iob, cob, 
              carbs_now, 
              minutes_since_meal,
              last_meal_carbs, 
              current_time, 
              basal_u_per_h, 
              basal_step_u, 
              cr):
    """The agent's observation (OBS_SIZE numbers).

    Args:
        cgm_hist: CGM readings
        ins_hist: insulin per step (U)
        iob: insulin on board (U) from InsulinTracker
        cob: carbs on board (g) from CarbTracker
        carbs_now: grams announced for a meal starting in the next step (0 if none)
        minutes_since_meal: minutes since the last announced meal
        last_meal_carbs: grams announced for that meal (0 if none)
        current_time: minutes since start of the day
        basal_u_per_h: Basal rate of patient (therapy)
        basal_step_u: Basal for one environment step (actions)
        cr: Carbohydrate Ratio (therapy)

    Returns:
        Observation for the given arguments.
    """
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    S = SLICES
    unit_scale = basal_u_per_h * BASAL_HOURS_SCALE   # U -> basal hours
    carb_scale = cr * unit_scale                     # g -> basal hours

    g = np.asarray(cgm_hist[-CGM_HISTORY:], dtype=np.float32)
    obs[S["cgm_hist"]] = (g - CGM_CENTER) / CGM_SCALE

    k = TREND_WINDOW_MIN // CGM_SAMPLE_MIN
    slope = (g[-1] - g[-1 - k]) / TREND_WINDOW_MIN          # mg/dL per min, last window
    older = (g[-1 - k] - g[-1 - 2 * k]) / TREND_WINDOW_MIN  # the window before that
    obs[S["cgm_trend"]] = [slope / TREND_SCALE, (slope - older) / TREND_SCALE]

    doses = np.asarray(ins_hist[-INSULIN_HISTORY:], dtype=np.float32)
    obs[S["ins_hist"]] = np.log1p(doses / basal_step_u)

    obs[S["iob"]] = iob / unit_scale
    obs[S["carbs_now"]] = carbs_now / carb_scale
    obs[S["cob"]] = cob / carb_scale
    since = MAX_MINUTES_SINCE_MEAL if minutes_since_meal is None else minutes_since_meal
    obs[S["since_meal"]] = np.clip(since, 0, MAX_MINUTES_SINCE_MEAL) / MAX_MINUTES_SINCE_MEAL
    obs[S["last_meal"]] = last_meal_carbs / carb_scale

    angle = 2 * math.pi * (current_time % MINUTES_PER_DAY) / MINUTES_PER_DAY
    obs[S["time_of_day"]] = [math.sin(angle), math.cos(angle)]

    return np.clip(obs, -OBSERVATION_LIMIT, OBSERVATION_LIMIT, out=obs)
