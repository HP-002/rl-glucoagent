from functools import lru_cache
from pathlib import Path
import csv

import numpy as np

FOODS_CSV = Path(__file__).resolve().parents[2] / "data" / "foods.csv"
DUMMY_MEALS = [
    # name, usual time (hrs), time sd (min), usual carbs (g), carbs sd (g)
    ("breakfast", 7.5, 30, 45, 10),
    ("lunch", 12.5, 30, 70, 10),
    ("dinner", 19.0, 30, 80, 15)
]

MIN_CARBS = 5
MINUTES_PER_DAY = 24 * 60
DRINK_PROBABILITY = 0.6

@lru_cache(maxsize=None)
def load_foods(path=FOODS_CSV):
    """Read the food list from the csv file.

    Returns:
        foods: `{slot: [{"food", "serving", "carbs"}, ...]}` where slot can be breakfast, lunch, dinner, snack or drink.
    """
    foods = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            foods.setdefault(row["slot"], []).append({
                "food": row["food"],
                "serving": row["serving"],
                "carbs": float(row["carbs_g"]),
            })
    return foods


def create_meal(rng, foods, slot, target_carbs):
    """Pick real foods for one meal.

    Args:
        rng: Random number generator
        foods: food list
        slot: Can be `"breakfast"`, `"lunch"`, `"dinner"` or `"snack"`
        target_carbs: approximate grams of carbohydrates

    Returns:
        carbs: grams of carbohydrates in the meal
        names: Meal eaten, e.g. `["1.5 x spaghetti (1 cup)", "1 x apple juice (1 cup)"]`
    """
    carbs = 0
    names = []

    # Have drink with probabiliy DRINK_PROBABILITY
    if slot != "snack" and rng.random() <= DRINK_PROBABILITY:
        drink = foods["drink"][rng.integers(len(foods["drink"]))]
        carbs += drink["carbs"]
        names.append(f"1 x {drink['food']} ({drink['serving']})")

    # The main meal (each food in half servings)
    main_meal = foods[slot][rng.integers(len(foods[slot]))]
    servings = round((target_carbs - carbs) / main_meal["carbs"] * 2) / 2   # Round to nearest half serving
    servings = min(3, max(0.5, servings))   # minimum 0.5 and maximum 3 servings
    carbs += servings * main_meal["carbs"]
    names.insert(0, f"{servings:g} x {main_meal['food']} ({main_meal['serving']})")

    return max(MIN_CARBS, int(round(carbs))), names


def create_snack(rng, foods):
    """Pick one serving of a random snack food.

    Args:
        rng: Random number generator
        foods: food list

    Returns:
        carbs: grams of carbohydrates
        names: Snack eaten `["1 x banana (1 medium)"]`
    """
    snack = foods["snack"][rng.integers(len(foods["snack"]))]
    return max(MIN_CARBS, int(round(snack["carbs"]))), [f"1 x {snack['food']} ({snack['serving']})"]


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
