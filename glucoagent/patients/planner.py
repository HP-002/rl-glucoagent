import numpy as np

from glucoagent.meal.meals import MIN_CARBS, MINUTES_PER_DAY
from glucoagent.patients.behavior import Behavior


class DayPlanner:
    def __init__(self, persona):
        self.persona = persona
        self.behavior = Behavior(persona)

    def _time_sd(self, meal):
        """Returns the meal time standard deviation in minutes. A person with higher
        regularity eats closer to their usual time and an irregular person with lower
        regularity eats with more variability.

        Args:
            meal: Meal slot from the persona.

        Returns:
            standard deviation in minutes.
        """
        return meal.time_sd * (1.5 - self.persona.regularness)

    def make_meals(self, rng, start_min, n_days):
        """Create meals for one episode according to the persona's meal habits.

        Args:
            rng: Random number generator
            start_min: episode start time in minutes
            n_days: number of days

        Returns:
            meals: Meals for the given range sorted by time. Each meal is `{"time", "name", "carbs"}`
        """
        end_min = start_min + (n_days * MINUTES_PER_DAY)

        first_day = start_min // MINUTES_PER_DAY
        last_day = (end_min - 1) // MINUTES_PER_DAY

        meals = []

        for day in range(first_day, last_day + 1):
            for meal in self.persona.meals:
                if rng.random() >= meal.prob:
                    continue

                time = day * MINUTES_PER_DAY + int(round(meal.time_h * 60 + rng.normal(0, self._time_sd(meal))))
                carbs = max(MIN_CARBS, int(round(rng.normal(meal.carbs, meal.carbs_sd))))
                forgot = self.behavior.forgets(rng=rng)
                carb_estimate = self.behavior.estimate_carbs(carbs, rng)

                if start_min <= time and time < end_min: 
                    meals.append({
                        "time": time,
                        "name": meal.name,
                        "carbs": carbs,
                        "announced": 0 if forgot else carb_estimate,
                    })

        meals.sort(key=lambda e: e["time"])
        return meals
