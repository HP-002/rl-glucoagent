from pathlib import Path

import numpy as np

from glucoagent.env.patient_env import PatientEnv
from glucoagent.patients.persona import resolve_persona, PERSONA_SEED


def build_environment(cfg, patient_name, seed):
    """Builds the PatientEnv for training. The persona comes from `env.train_persona`"""
    env_cfg = cfg["env"]
    persona_rng = np.random.default_rng([seed, PERSONA_SEED])
    persona = resolve_persona(env_cfg.get("train_persona", "none"), patient_name, persona_rng)
    return PatientEnv(patient_name=patient_name,
                      action_mode=env_cfg["action_mode"],
                      n_days=env_cfg["n_days"],
                      cgm_noise=env_cfg["cgm_noise"],
                      persona=persona,
                      start_hour=env_cfg["start_hour"],
                      start_bg_range=tuple(env_cfg["start_bg_range"]),
                      warmup_min=env_cfg["warmup_min"],
                      body_seed=seed,
                      cgm_seed=seed)


def make_output_dir(cfg):
    """Creates and returns the output directory `output_dir/run_name` of the run"""
    output_dir = Path(cfg.get("output_dir"), cfg.get("run_name", cfg.get("algo", "run")))
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
