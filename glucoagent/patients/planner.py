from glucoagent.meal.meals import MIN_CARBS, MINUTES_PER_DAY, load_foods, create_meal, create_snack
from glucoagent.patients.behavior import Behavior


class DayPlanner:
    def __init__(self, persona, foods=None):
        self.persona = persona
        self.behavior = Behavior(persona)
        self.foods = foods if foods is not None else load_foods()
        meal_times = [meal.time_h for meal in persona.meals]
        self.snack_time_window_h = (min(meal_times), max(meal_times)) # Snacks are eaten between the meals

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

    def _make_meal(self, rng, time, name, carbs, foods):
        """Get forget and carb-count for meal. Returns the meal dict."""
        forgot = self.behavior.forgets(rng=rng)
        carb_estimate = self.behavior.estimate_carbs(carbs, rng)
        return {
            "time": time,
            "name": name,
            "carbs": carbs,
            "announced": 0 if forgot else carb_estimate,
            "foods": foods,
        }

    def make_meals(self, rng, start_min, n_days):
        """Create meals for one episode according to the persona's meal habits.

        Args:
            rng: Random number generator
            start_min: episode start time in minutes
            n_days: number of days

        Returns:
            meals: Meals for the given range sorted by time. Each meal is `{"time", "name", "carbs", "announced", "foods"}`
        """
        end_min = start_min + (n_days * MINUTES_PER_DAY)

        first_day = start_min // MINUTES_PER_DAY
        last_day = (end_min - 1) // MINUTES_PER_DAY

        meals = []

        for day in range(first_day, last_day + 1):
            day_start = day * MINUTES_PER_DAY

            for meal in self.persona.meals:
                if rng.random() >= meal.prob:
                    continue

                time = day_start + int(round(meal.time_h * 60 + rng.normal(0, self._time_sd(meal))))
                if not (start_min <= time < end_min):
                    continue

                target = max(MIN_CARBS, rng.normal(meal.carbs, meal.carbs_sd))
                carbs, foods = create_meal(rng, self.foods, meal.name, target)
                meals.append(self._make_meal(rng, time, meal.name, carbs, foods))

            n_snacks = rng.poisson(self.persona.snacks_per_day)
            for _ in range(n_snacks):
                time = day_start + int(round(rng.uniform(*self.snack_time_window_h) * 60))
                if not (start_min <= time < end_min):
                    continue

                carbs, foods = create_snack(rng, self.foods)
                meals.append(self._make_meal(rng, time, "snack", carbs, foods))

        meals.sort(key=lambda e: e["time"])
        return meals
