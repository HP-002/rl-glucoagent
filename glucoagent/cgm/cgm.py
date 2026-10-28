"""
Continuous Glucose Monitor Device

Measures the glucose level under the skin which trails by approximately
15 minutes. Adds Noise to the reading as well to mimic practical devices.
"""
import numpy as np

from glucoagent.cgm.noise import make_noise


class CGM:
    """Continuous glucose monitor: reading = g_sub + noise, clipped to the sensor range.
    No clock inside: the env calls measure() every `sample_min` minutes."""

    def __init__(self, rng, noise="AR1", sample_rate=5, min=40.0, max=400.0):
        """Continuous Glucose Monitor
        
        Args:
            rng: Random number Generator
            noise: Noise Type. Can be "AR1" or "none".
            sample_rate: Measure reading after every this many minutes.
            min: Minimum possible reading by device.
            max: Maximum possible reading by device.
        """
        self.sample_rate = sample_rate
        self.min = min
        self.max = max
        
        self.noise = make_noise(noise, rng)
        self.noise.reset()

        self.last_reading = None

    def reset(self):
        self.last_reading = None
        self.noise.reset()

    def measure(self, g_sub):
        """Adds noise to the `g_sub` and clips it to the device range.

        Args:
            g_sub: glucose under skin.

        Returns:
            reading: glucose reading by the device after noise and clipping.
        """
        # Add Noise
        reading = g_sub + self.noise.sample()

        # Clip to the device limits
        reading = float(np.clip(reading, self.min, self.max))
        
        self.last_reading = reading
        return reading