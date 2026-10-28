import numpy as np


class NoNoise:
    """Sensor without noise"""

    def reset(self):
        pass

    def sample(self):
        return 0.0


class AR1Noise:
    """Sensor error that drifts slowly: each reading keeps `rho` of the last error.

    Ran simglucose and produced noise to get the following statistics:
        Standard Deviation = 11.7 mg/dL
        rho = 0.9
    """

    def __init__(self, rng, sigma=11.7, rho=0.9):
        self.rng = rng
        self.sigma = sigma
        self.rho = rho
        self.value = 0.0

    def reset(self):
        self.value = self.sigma * self.rng.standard_normal()

    def sample(self):
        # AR1 noise = (rho * value) + sqrt(1 - rho**2) * sigma * N(0, 1)
        self.value = (self.rho * self.value) + (np.sqrt(1 - self.rho**2) * self.sigma * self.rng.standard_normal())
        return self.value


def make_noise(type, rng):
    """Return the noise according to the type:
        - 'none': NoNoise()
        - 'AR1': AR1Noise(rng)
    Raises ValueError for unknown kind.
    
    Args:
        `type`: Type of noise
        `rng`: Random number generator
    Returns:
        Noise
    """
    if type == "none":
        return NoNoise()
    if type == "AR1":
        return AR1Noise(rng)
    raise ValueError(f"Unknown noise kind: {type}")