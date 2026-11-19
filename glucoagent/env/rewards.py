import math
import numpy as np

BG_LOW_LIMIT = 40
BG_HIGH_LIMIT = 600

TARGET_LOW = 90.0
TARGET_HIGH = 140.0
# Got the constants from risk(70) = 25, risk(40) = 100, risk(180) = 5 and risk(300) = 30
LOW_A = 31
LOW_S = 35
HIGH_A = 10
HIGH_S = 115

MAX_RISK = 100.0 
TERMINAL_PENALTY = -100

def risk(bg):
    """Returns the risk for blood glucose level. The glucose optimal range is 90-140.
    The risk is 1 at the extremes and 0 in the middle so the risk in minimum. The risk
    grows exponentially outside the optimal range. It grows faster for lows than it 
    does for highs.
    
     - For Low:    risk = 1 + 31 * (e^((90 - bg)/34.9) - 1)
     - For High:   risk = 1 + 10 * (e^((bg - 140)/115) - 1)
     - For Middle: risk = ((bg - 115) / 25)^2
    """
    if bg < TARGET_LOW:
        risk = 1 + LOW_A * (math.exp((TARGET_LOW - bg) / LOW_S) - 1)
    elif bg > TARGET_HIGH:
        risk = 1 + HIGH_A * (math.exp((bg - TARGET_HIGH) / HIGH_S) - 1)
    else:
        center = (TARGET_LOW + TARGET_HIGH) / 2
        half = (TARGET_HIGH - TARGET_LOW) / 2
        risk = ((bg - center) / half) ** 2
    return min(risk, MAX_RISK)

def terminal_reason(bg):
    """Returns why the episode terminated.

    Returns:
        `"hypo"` if bg is below `BG_LOW_LIMIT`, `"hyper"` if bg is above `BG_HIGH_LIMIT`, else `None`.
    """
    if bg < BG_LOW_LIMIT:
        return "hypo"
    if bg > BG_HIGH_LIMIT:
        return "hyper"
    return None

def is_terminal(bg):
    """Return true if bg is outside the minumin and maximum range."""
    return bg < BG_LOW_LIMIT or bg > BG_HIGH_LIMIT

def compute_reward(bg):
    """Returns the reward based on the blood glucose level. The reward is:
            r = 1 - risk/100

    If terminated then an additional -100 is applied as penalty.
    """
    reward = 1 - (risk(bg) / 100)

    if is_terminal(bg):
        reward += TERMINAL_PENALTY

    return reward
