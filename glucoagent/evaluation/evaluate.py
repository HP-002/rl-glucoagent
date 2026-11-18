"""
Policy Evaluation

Runs a policy on the virtual patients and reports how well it kept the blood
glucose in range.
"""

import numpy as np

from glucoagent.body.params import list_patients
from glucoagent.controllers.basal_bolus import BasalBolus
from glucoagent.env.patient_env import PatientEnv
from glucoagent.patients.persona import resolve_persona, PERSONA_SEED

EPISODE_LENGTH = 5             
SEED = 42                 
PERSONA = "auto" # Fixed persona per patient (deterministic)
ACTION_MODE = "continuous" # Can be "discrete" or "continuous"

RANGE_LOW = 70.0         
RANGE_HIGH = 180.0


def evaluate(policy, patient_name, action_mode=ACTION_MODE, n_days=EPISODE_LENGTH, seed=SEED, persona=PERSONA):
    """Runs one episode of a policy on one patient

    Args:
        policy: Policy that picks the actions.
        patient_name: virtual patient from data
        action_mode: Action space of the environment.
        n_days: Length of the episode in days
        seed: Fixed seed for body and CGM device 
        persona: `"auto"`, `"random"`, `"none"` or a persona id (see `resolve_persona`)

    Returns:
        Dictionary with the persona id, the percent of time in range, below range and above
        range, the mean glucose, the total insulin, if the episode ended
        early and the glucose, doses and announced carbs of every step.
    """
    persona = resolve_persona(persona, patient_name, np.random.default_rng([seed, PERSONA_SEED]))
    env = PatientEnv(patient_name, action_mode=action_mode, n_days=n_days, persona=persona, body_seed=seed, cgm_seed=seed)
    policy.reset()
    obs, info = env.reset()

    minutes = []
    bg = []
    doses = []
    carbs = []
    insulin = 0.0
    severe = False  # True if glucose ever left the safe range (ends a training episode but not eval episode)
    while env.t < env.t_end: # Run the full episode even after a severe low/high
        action = policy.act(obs, info)
        obs, _, terminated, _, info = env.step(action)
        severe = severe or terminated
        minutes.append(info["sim_minute"])
        bg.append(info["bg"])
        doses.append(info["dose_u"])
        carbs.append(info["carbs_announced_g"])
        insulin += info["dose_u"]

    bg = np.array(bg)
    return {
        "persona": persona.id if persona is not None else "none",
        "in_range": 100 * np.mean((bg >= RANGE_LOW) & (bg <= RANGE_HIGH)),
        "below": 100 * np.mean(bg < RANGE_LOW),
        "above": 100 * np.mean(bg > RANGE_HIGH),
        "mean_bg": bg.mean(),
        "insulin_u": insulin,
        "terminated": severe,
        "trace": {"minutes": minutes, "bg": bg, "doses": doses, "carbs": carbs},
    }

def evaluate_agent(agent, patients, action_mode="discrete", n_days=1, seed=42, persona=PERSONA):
    """Evaluate the agent on all patients.

    Returns:
        results: Dict of patient name to results.
        summary: Average in_range, below, above, mean_bg for all patients, and the number of patients whose episode terminated early.
    """
    results = {}
    for name in patients:
        results[name] = evaluate(agent, name, action_mode=action_mode, n_days=n_days, seed=seed, persona=persona)

    # For combined metrics
    in_range, below, above, mean_bg = [], [], [], []
    terminated = 0
    for r in results.values():
        in_range.append(r["in_range"])
        below.append(r["below"])
        above.append(r["above"])
        mean_bg.append(r["mean_bg"])
        if r["terminated"]:
            terminated += 1

    summary = {
        "in_range": float(np.mean(in_range)),
        "below": float(np.mean(below)),
        "above": float(np.mean(above)),
        "mean_bg": float(np.mean(mean_bg)),
        "terminated": terminated,
    }
    return results, summary

def bb_evaluate(persona=PERSONA):
    policy = BasalBolus(ACTION_MODE)
    results = []

    print(
        f"{'patient':<16}"
        f"{'persona':<15}"
        f"{'in range %':>12}"
        f"{'below %':>10}"
        f"{'above %':>10}"
        f"{'mean bg':>10}"
        f"{'early end':>11}"
    )

    for name in list_patients():
        r = evaluate(policy, name, persona=persona)
        results.append(r)

        print(
            f"{name:<16}"
            f"{r['persona']:<15}"
            f"{r['in_range']:12.1f}"
            f"{r['below']:10.1f}"
            f"{r['above']:10.1f}"
            f"{r['mean_bg']:10.1f}"
            f"{str(r['terminated']):>11}"
        )
    avg_in_range = np.mean([r["in_range"] for r in results])
    avg_below = np.mean([r["below"] for r in results])
    avg_above = np.mean([r["above"] for r in results])
    avg_mean_bg = np.mean([r["mean_bg"] for r in results])

    print(
        f"{'average':<31}"
        f"{avg_in_range:12.1f}"
        f"{avg_below:10.1f}"
        f"{avg_above:10.1f}"
        f"{avg_mean_bg:10.1f}"
    )
