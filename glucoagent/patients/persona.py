from dataclasses import dataclass

@dataclass(frozen=True)
class Meal:
    name: str       # "breakfast", "lunch", etc.
    time_h: float   # Regular meal time in hours
    time_sd: float  # Meal time standard deviation in minutes
    prob: float     # probability of eating
    carbs: float    # Regular size of meal in g
    carbs_sd: float # Meal size standard deviation in g


@dataclass(frozen=True)
class Persona:
    id: str                 # person id
    name: str               # name of person "adult#01"
    type: str               # "student", "office worker", etc.
    meals: list[Meal]       # list of Meals
    regularness: float=0.8  # how regular the schedule is
    carb_skill: float=0.8   # how accurate carb counting is

