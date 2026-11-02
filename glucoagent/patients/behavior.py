


class Behavior:
    """Carb counting, forgetting meals announcement."""

    def __init__(self, persona, carb_error_scale=0.4):
        self.persona = persona
        self.carb_error_scale = carb_error_scale

    def estimate_carbs(self, true_carbs, rng):
        """Returns what the person announces. Small meals are over-counted 
        and big meals are under-counted.

        Args:
            true_carbs: grams of carbohydrates actually eaten
            rng: Random number generator

        Returns:
            estimated grams of carbohydrates.
        """
        rel_sd = self.carb_error_scale * (1 - self.persona.carb_skill)
        return max(0, int(round(true_carbs * (1 + rng.normal(0, rel_sd)))))

    def forgets(self, rng):
        """Returns True if the person forgets to announce this meal.

        Args:
            rng: Random number generator
        """
        return rng.random() < 0.02 + 0.15 * (1 - self.persona.regularness)

