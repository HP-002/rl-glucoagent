import numpy as np

COLORS = {
    "main": "#1f77b4",       # main series (BG, smoothed lines)
    "raw": "#7f7f7f",        # raw / per-episode values
    "range": "#2ca02c",      # 70-180 band, in range
    "low": "#d62728",        # < 70
    "very_low": "#8b0000",   # < 54
    "high": "#ff9e0b",       # > 180
    "very_high": "#b35900",  # > 250
    "meal": "#555555",       # announced meal
    "forgot": "#9467bd",     # forgotten meal (eaten, not announced)
    "insulin": "#17becf",
    "dqn": "#1f77b4",
    "bb": "#ff7f0e",
}

LINE = 1.0       # main lines
THIN = 0.6       # raw / noisy lines
REF = 0.8        # reference lines (thresholds)


def moving_average(values, window):
    """Mean of the last `window` values. NaN values are ignored."""
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return values
    out = np.full_like(values, np.nan)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1:i + 1]
        if not np.all(np.isnan(chunk)):
            out[i] = np.nanmean(chunk)
    return out
