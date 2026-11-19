"""
Episode Loggger

Collects the env info of every step of one episode.

The triple G is intentional to avoid confusion with native python `logging` package.
"""

from glucoagent.env.actions import basal_step
from glucoagent.env.observation import DECISION_STEP_MIN
from glucoagent.loggging.metrics import episode_metrics, meal_table

# Episode metadata from the reset info
EP_METADATA_KEYS = ["patient", "persona", "start_bg", "start_hour", "t_start", "t_end", "body_seed", "cgm_seed", "basal_u_per_h", "cr", "cf"]

# Trace columns - one row per step
TRACE_COLUMNS = ["step", "minute", "action", "dose_u", "clipped", "announced_g", "carbs_eaten_g", "bg", "g_sub", "cgm", 
                 "cgm_noise", "iob", "cob", "risk", "reward", "terminated", "terminal_reason"]


class EpisodeLoggger:
    """Usage:

        obs, info = env.reset()
        episode_loggger = EpisodeLoggger(info)
        while ...:
            obs, reward, terminated, truncated, info = env.step(action)
            episode_loggger.log_step(info)
        episode_loggger.metrics()
    """

    def __init__(self, reset_info):
        """Starts the episode from the info returned by `env.reset()`."""
        self.meta = {k: reset_info[k] for k in EP_METADATA_KEYS}
        self.meals = reset_info["meals"]
        self.initial_bg = float(reset_info["bg"])
        self.basal_step_u = basal_step(reset_info["basal_u_per_h"], DECISION_STEP_MIN)
        self.rows = []
        self._prev_info = reset_info

    def log_step(self, info):
        """Adds one row for the step that produced `info`."""
        self.rows.append({
            "step": len(self.rows) + 1,
            "minute": info["sim_minute"],
            "action": info["action"],
            "dose_u": float(info["dose_u"]),
            "clipped": bool(info["clipped"]),
            "announced_g": float(self._prev_info["carbs_announced_g"]),
            "carbs_eaten_g": float(info["carbs_eaten_g"]),
            "bg": float(info["bg"]),
            "g_sub": float(info["g_sub"]),
            "cgm": float(info["cgm"]),
            "cgm_noise": float(info["cgm_noise"]),
            "iob": float(info["iob"]),
            "cob": float(info["cob"]),
            "risk": float(info["risk"]),
            "reward": float(info["reward"]),
            "terminated": info["terminal_reason"] is not None,
            "terminal_reason": info["terminal_reason"],
        })
        self._prev_info = info

    def __len__(self):
        return len(self.rows)

    def trace(self):
        """The trace as columns `{name: [value per step]}`."""
        return {c: [row[c] for row in self.rows] for c in TRACE_COLUMNS}

    def metrics(self):
        """Episode aggregates (see `episode_metrics`)."""
        return episode_metrics(self.trace(), self.meals, self.basal_step_u)

    def meal_table(self):
        """One row per eaten meal."""
        return meal_table(self.trace(), self.meals, self.basal_step_u, self.initial_bg)
