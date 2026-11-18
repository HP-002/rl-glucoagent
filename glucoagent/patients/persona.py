from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import yaml

PERSONAS_YAML = Path(__file__).resolve().parents[2] / "data" / "personas.yaml"

# Extra seed for persona rng
PERSONA_SEED = 6

# Teenagers usually eat more than adults
ADOLESCENT_CARB_SCALE = 1.2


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
    id: str                     # persona "office_worker"
    groups: tuple[str, ...]     # age groups it fits ("adult", "adolescent", "child")
    meals: tuple[Meal, ...]     # list of Meals
    regularness: float = 0.8    # how regular the schedule is
    carb_skill: float = 0.8     # how accurate carb counting is
    snacks_per_day: float = 0.0 # average number of snacks per day


@lru_cache(maxsize=None)
def _read_personas(path=PERSONAS_YAML):
    """Read and load personas from the yaml file."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    personas = {}
    for persona_id, spec in raw.items():
        personas[persona_id] = Persona(
            id=persona_id,
            groups=tuple(spec["groups"]),
            meals=tuple(Meal(*row) for row in spec["meals"]),
            regularness=spec.get("regularness", 0.8),
            carb_skill=spec.get("carb_skill", 0.8),
            snacks_per_day=spec.get("snacks_per_day", 0.0),
        )
    return personas


def load_persona(persona_id, path=PERSONAS_YAML):
    """Returns the persona with the given id, e.g. `"office_worker"`."""
    personas = _read_personas(path)
    if persona_id not in personas:
        raise KeyError(f"Unknown persona {persona_id}. Avaliable: {list(personas)}")
    return personas[persona_id]


def list_personas(group=None, path=PERSONAS_YAML):
    """Returns the personas that for group (all if `group` is None)"""
    return [p for p in _read_personas(path).values() if group is None or group in p.groups]


def scale_carbs(persona, factor):
    """Returns a copy of the persona with every meal size multiplied by `factor`."""
    meals = tuple(replace(m, carbs=m.carbs * factor, carbs_sd=m.carbs_sd * factor) for m in persona.meals)
    return replace(persona, meals=meals)


def _options_for(patient_name, path):
    """Returns the patient's age group, patient number and the personas."""
    group, number = patient_name.split("#")
    options = list_personas(group, path)
    if not options:
        raise ValueError(f"No persona for group {group}")
    return group, int(number), options


def _scale_for_adolescent(persona, group):
    if group == "adolescent" and "adult" in persona.groups:
        return scale_carbs(persona, ADOLESCENT_CARB_SCALE)
    return persona


def persona_for(patient_name, path=PERSONAS_YAML):
    """Fixed persona for each patient. Used for evaluation.

    Args:
        patient_name: e.g. `"adult#001"`
    Returns:
        persona: the persona for this patient
    """
    group, number, options = _options_for(patient_name, path)
    persona = options[(number - 1) % len(options)]
    return _scale_for_adolescent(persona, group)


def random_persona(patient_name, rng, path=PERSONAS_YAML):
    """Random persona from the patient's age group. Used for training.

    Args:
        patient_name: e.g. `"adult#001"`
        rng: Random number generator
    Returns:
        persona: a persona that fits the patient's age group
    """
    group, _, options = _options_for(patient_name, path)
    persona = options[rng.integers(len(options))]
    return _scale_for_adolescent(persona, group)


def resolve_persona(setting, patient_name, rng=None, path=PERSONAS_YAML):
    """Turns a config value into a persona.

    Args:
        setting: Can be `"none"` (dummy meals), `"auto"` (fixed persona_for), `"random"` (random_persona) or persona id like `"office_worker"`
        patient_name: Name of the patient `"adult#001"`
        rng: Random number generator

    Returns:
        persona: the persona or None for dummy meals
    """
    if setting is None or setting == "none":
        return None
    if setting == "auto":
        return persona_for(patient_name, path)
    if setting == "random":
        if rng is None:
            raise ValueError("persona 'random' needs an rng")
        return random_persona(patient_name, rng, path)
    return load_persona(setting, path)
