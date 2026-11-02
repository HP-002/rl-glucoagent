"""
Basal-Bolus Controller

The standard clinical baseline. Every step the patient gets their basal insulin.
On a meal step it also gets a bolus for the announced carbs, plus a correction
if the glucose is high. It only uses the therapy settings, not the observation.
"""
import numpy as np

from glucoagent.controllers.base import Policy
from glucoagent.env.actions import DOSE_LEVELS, basal_step

CORRECTION_THRESHOLD = 150.0   # Only correct when cgm is above this
GLUCOSE_TARGET = 140.0         # Correction brings glucose down to this


class BasalBolus(Policy):
    """Basal every step, plus carbs/CR + (cgm - target)/CF on meal steps."""

    def __init__(self, mode="continuous"):
        """Basal-Bolus Controller

        Args:
            mode: Action type. Can be "discrete" or "continuous".
        """
        self.mode = mode

    def get_units(self, info):
        """Insulin units to deliver over the next step.

        Args:
            info: info dict from the environment, with "cgm", "carbs_announced_g"
                and "therapy".

        Returns:
            units: basal for the step, plus bolus if a meal is announced.
        """
        therapy = info["therapy"]
        units = basal_step(therapy.basal_u_per_h)

        carbs = info["carbs_announced_g"]
        if carbs > 0:
            units += carbs / therapy.cr

            cgm = info["cgm"]
            if cgm > CORRECTION_THRESHOLD:
                units += (cgm - GLUCOSE_TARGET) / therapy.cf

        return units

    def get_cont_action(self, info):
        """Continuous action: the units themselves."""
        return self.get_units(info)

    def get_discrete_action(self, info):
        """Discrete action: index of the dose level closest to the units.
        Levels are multiples of the basal step, so the units are divided by it first."""
        basal_step_u = basal_step(info["therapy"].basal_u_per_h)
        multiple = self.get_units(info) / basal_step_u
        return int(np.argmin(np.abs(DOSE_LEVELS - multiple)))

    def act(self, obs, info):
        if self.mode == "continuous":
            return self.get_cont_action(info)
        if self.mode == "discrete":
            return self.get_discrete_action(info)
        raise ValueError(f"Unknown mode for action: {self.mode}")
