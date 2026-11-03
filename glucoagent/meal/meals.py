import numpy as np

DUMMY_MEALS = [
    # name, usual time (hrs), time sd (min), usual carbs (g), carbs sd (g)
    ("breakfast", 7.5, 30, 45, 10),
    ("lunch", 12.5, 30, 70, 10),
    ("dinner", 19.0, 30, 80, 15)
]

MIN_CARBS = 5
MINUTES_PER_DAY = 24 * 60

def make_meals(rng, start_min, n_days):
    """Create meals for one episode.
    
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
        for name, avg_time, time_sd, avg_carbs, carbs_sd in DUMMY_MEALS:
            time = day * MINUTES_PER_DAY + int(round(avg_time * 60 + rng.normal(0, time_sd)))
            carbs = max(MIN_CARBS, int(round(rng.normal(avg_carbs, carbs_sd))))

            if start_min <= time and time < end_min:
                meals.append({
                    "time": time,
                    "name": name,
                    "carbs": carbs,
                    "announced": carbs,
                })

    meals.sort(key=lambda e: e["time"])
    return meals
