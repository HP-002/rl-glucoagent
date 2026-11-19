"""
Policy Evaluation

Runs a policy on the virtual patients and reports how well it kept the blood
glucose in range.
"""
import math
from pathlib import Path

import numpy as np

from glucoagent.body.params import list_patients
from glucoagent.controllers.basal_bolus import BasalBolus
from glucoagent.env.patient_env import PatientEnv
from glucoagent.loggging.loggger import EpisodeLoggger
from glucoagent.loggging.run import make_run_dir, clear_dir, write_csv, write_json
from glucoagent.patients.persona import resolve_persona, PERSONA_SEED

EPISODE_LENGTH = 5             
SEED = 42                 
PERSONA = "auto" # Fixed persona per patient (deterministic)
ACTION_MODE = "continuous" # Can be "discrete" or "continuous"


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
        Dictionary with the patient, the persona id, every episode metric (see `episode_metrics`),
        the full trace (`{column: [value per step]}`) and the meal table (one row per eaten meal).
    """
    persona = resolve_persona(persona, patient_name, np.random.default_rng([seed, PERSONA_SEED]))
    env = PatientEnv(patient_name, action_mode=action_mode, n_days=n_days, persona=persona, body_seed=seed, cgm_seed=seed)
    policy.reset()
    obs, info = env.reset()
    episode_loggger = EpisodeLoggger(info)

    while env.t < env.t_end: # Run the full episode even after a severe low/high
        action = policy.act(obs, info)
        obs, _, _, _, info = env.step(action)
        episode_loggger.log_step(info)

    return {
        "patient": patient_name,
        "persona": persona.id if persona is not None else "none",
        **episode_loggger.metrics(),
        "trace": episode_loggger.trace(),
        "meals": episode_loggger.meal_table(),
    }


def _mean(values):
    """Mean that ignores NaN."""
    values = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(values)) if values else math.nan


def summarize(results):
    """Average of every numeric metric over the patients, and the number of patients whose
    episode had a severe low/high (`terminated`)."""
    first = next(iter(results.values()))
    numeric = [k for k, v in first.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)]

    summary = {k: _mean([r[k] for r in results.values()]) for k in numeric}
    summary["terminated"] = sum(r["terminated"] for r in results.values())
    return summary


def save_results(results, summary, out_dir):
    """Writes `summary.json`, `per_patient.csv`, `traces/<patient>.csv` and `meals/<patient>.csv`. in tge `out_dir`"""
    out_dir = clear_dir(out_dir)
    write_json(out_dir / "summary.json", summary)

    per_patient = [{k: v for k, v in r.items() if k not in ("trace", "meals")} for r in results.values()]
    write_csv(out_dir / "per_patient.csv", per_patient)

    for name, r in results.items():
        trace = r["trace"]
        rows = [dict(zip(trace, values)) for values in zip(*trace.values())]
        write_csv(out_dir / "traces" / f"{name}.csv", rows)
        write_csv(out_dir / "meals" / f"{name}.csv", r["meals"])


def evaluate_agent(agent, patients=None, action_mode=ACTION_MODE, n_days=EPISODE_LENGTH, seed=SEED, persona=PERSONA, out_dir=None):
    """Evaluate the agent on all patients.

    Args:
        agent: Policy that picks the actions.
        patients: patient names (all patients if None).
        action_mode: `"discrete"` or `"continuous"` (defualt).
        n_days: Length of each episode. Defualt is 5.
        seed: Seed for RNG.
        persona: Persona type. Defaults to `"auto"` for deterministic evaluation.
        out_dir: if given, the results are saved there (see `save_results`)

    Returns:
        results: Dict of patient name to results.
        summary: The eval settings, the average of every metric over the patients and the number of patients whose episode had a severe low/high.
    """
    patients = list(patients) if patients is not None else list_patients()

    results = {}
    for name in patients:
        results[name] = evaluate(agent, name, action_mode=action_mode, n_days=n_days, seed=seed, persona=persona)

    summary = {
        "policy": type(agent).__name__,
        "action_mode": action_mode,
        "n_days": n_days,
        "seed": seed,
        "persona": persona,
        "patients": patients,
        **summarize(results),
    }

    if out_dir is not None:
        save_results(results, summary, out_dir)

    return results, summary


def bb_evaluate(persona=PERSONA, output_dir=None, run_name="basal_bolus"):
    """Evaluates the basal-bolus baseline on all patients and prints a table.

    Args:
        persona: see `evaluate`
        output_dir: if given, `output_dir/run_name` is wiped and the results are saved in its `eval/`.
        run_name: directory name of the baseline run.

    Returns:
        results, summary
    """
    out_dir = None
    if output_dir is not None:
        out_dir = Path(make_run_dir(output_dir, run_name)) / "eval"

    policy = BasalBolus(ACTION_MODE)
    results, summary = evaluate_agent(policy, action_mode=ACTION_MODE, persona=persona, out_dir=out_dir)

    print(
        f"{'patient':<16}"
        f"{'persona':<15}"
        f"{'in range %':>12}"
        f"{'below %':>10}"
        f"{'above %':>10}"
        f"{'mean bg':>10}"
        f"{'early end':>11}"
    )

    for name, r in results.items():
        print(
            f"{name:<16}"
            f"{r['persona']:<15}"
            f"{r['in_range']:12.1f}"
            f"{r['below']:10.1f}"
            f"{r['above']:10.1f}"
            f"{r['mean_bg']:10.1f}"
            f"{str(r['terminated']):>11}"
        )

    print(
        f"{'average':<31}"
        f"{summary['in_range']:12.1f}"
        f"{summary['below']:10.1f}"
        f"{summary['above']:10.1f}"
        f"{summary['mean_bg']:10.1f}"
    )
    if out_dir is not None:
        print(f"Saved results to {out_dir}")

    return results, summary
