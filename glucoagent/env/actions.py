import numpy as np
from gymnasium import spaces

DOSE_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 5, 8, 12, 18, 27, 40], dtype=float)
MAX_UNITS_PER_STEP = 30.0


def basal_step(basal_u_per_h, dt_min=10):
    """Basal insulin for one decision step (U)."""
    return basal_u_per_h * dt_min / 60


def make_action_space(mode):
    """The Gymnasium action space depending on mode. Mode can `"discrete"` or `"continuous"`."""
    if mode == "discrete":
        return spaces.Discrete(len(DOSE_LEVELS))
    if mode == "continuous":
        return spaces.Box(0.0, MAX_UNITS_PER_STEP, shape=(1,), dtype=np.float32)
    raise ValueError(f"Unknown mode for action: {mode}")


def raw_action(action, mode):
    """Returns the action as a number for logging."""
    if mode == "discrete":
        return int(action)  # integer index

    if mode == "continuous":
        return float(np.asarray(action).ravel()[0]) # floating units


def is_clipped(action, mode):
    """Returns True if a continuous action is outside [0, MAX_UNITS_PER_STEP] and gets clipped."""
    if mode == "discrete":
        return False    # Always return False for discrete

    if mode == "continuous":
        units = raw_action(action, mode)
        return not (0.0 <= units <= MAX_UNITS_PER_STEP)


def action_to_units(action, mode, basal_step_u):
    """Insulin units to deliver over the next step."""
    if mode == "discrete":
        return float(DOSE_LEVELS[int(action)] * basal_step_u)
    
    if mode == "continuous":
        units = float(np.asarray(action).ravel()[0])
        return float(np.clip(units, 0.0, MAX_UNITS_PER_STEP))
    
    raise ValueError(f"Unknown mode for action: {mode}")
