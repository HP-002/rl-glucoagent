"""
Insulin Tracker

Standard tracker which keeps track of how much insulin is in effect.
Insulin does not take effect directly in the body. It's effect increases
since injected until it reaches a peak and then degrades. This is called
exponential insulin model used by standard pumps in the industry.
"""

import numpy as np
import math

class InsulinTracker:
    def __init__(self, insulin_effect_duration=300.0):
        """Initialize Insulin Tracker.
        
        Args:
            insulin_effect_duration: Number of minutes an insulin dosage stays in effect. Default value is 300 as industry standard.
        """
        self.insulin_effect_duration = insulin_effect_duration
        self.doses = []

    def reset(self):
        self.doses = []

    def add(self, current_t, units):
        """Adds the insulin dosage to the list of doses.
        
        Args:
            current_t: current time for the dosage.
            units: units of insulin given.
        """
        if units > 0:
            self.doses.append((current_t, units))

    def _iob_fraction(self, t, peak=75.0):
        """Returns the proportion of the dose still in effect t minutes after it was given
        following exponential insulin model.
        
        Args:
            t: Time since dosage.
            peak: Time at which the effect is at peak. Degrades after that.
        """
        if t <= 0:
            return 1.0
        if t >= self.insulin_effect_duration:
            return 0.0
        tau = peak * (1 - peak / self.insulin_effect_duration) / (1 - 2 * peak / self.insulin_effect_duration)
        a = 2 * tau / self.insulin_effect_duration
        s = 1 / (1 - a + (1 + a) * math.exp(-self.insulin_effect_duration / tau))
        return 1 - s * (1 - a) * ((t * t / (tau * self.insulin_effect_duration * (1 - a)) - t / tau - 1) * math.exp(-t / tau) + 1)

    def iob(self, now):
        """Returns the insulin currently in body now.
        
        Args:
            now: current time.
        
        Returns:
            Units of insulin.
        """
        self.doses = [(t, u) for t, u in self.doses if now - t < self.insulin_effect_duration]
        return sum(u * self._iob_fraction(now - t) for t, u in self.doses)


