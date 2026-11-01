"""
Load and validate the 30 virtual patients from `data/therapy.csv` and `data/vpatient_params.csv`.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PARAMS_CSV = "vpatient_params.csv"
THERAPY_CSV = "therapy.csv"

PARAM_NAMES = ["BW", "kabs", "kmax", "kmin", "b", "d", "Vg", "Vi", "Vmx", "Km0", 
               "k2", "k1", "p2u", "m1", "m2", "m4", "m30", "ki", "kp1", "kp2", 
               "kp3", "f", "ke1", "ke2", "Fsnc", "Vm0", "kd", "ksc", "ka1", "ka2", 
               "Ib", "EGPb"]


@dataclass(frozen=True)
class Therapy:
    """What a clinician knows about the patient."""
    basal_u_per_h: float
    cr: float           # g/U
    cf: float           # mg/dL per U
    tdi: float          # U/day
    bw: float           # kg
    age: float          # years
    age_group: str      # child | adolescent | adult


@dataclass(frozen=True)
class Patient:
    """One virtual patient.
    
    Basal initial states and therapy values from data.
    """
    name: str
    age_group: str
    params: dict
    x0: tuple           # basal initial states
    therapy: Therapy


def _read_csv(path):
    """Read a CSV and convert data into dict {Name: {column: float}}."""
    rows = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            name = row.pop("Name")
            rows[name] = {k: float(v) for k, v in row.items()}
    return rows


def list_patients():
    """Names of all patients"""
    return list(_read_csv(DATA_DIR / PARAMS_CSV))


def load_patient(name, validate=True):
    """Build a Patient from both CSV files"""
    params = _read_csv(DATA_DIR / PARAMS_CSV)[name]
    therapy = _read_csv(DATA_DIR / THERAPY_CSV)[name]
    age_group = name.split("#")[0]
    therapy = _read_therapy(params, therapy, age_group)
    x0 = tuple(params[f"x0_{i}"] for i in range(1, 14))
    patient = Patient(name, age_group, params, x0, therapy)
    if validate:
        validate_patient(patient)
    return patient


def _read_therapy(row, q, age_group):
    """Therapy settings"""
    return Therapy(
        basal_u_per_h=row["u2ss"] * row["BW"] / 6000 * 60,
        cr=q["CR"],
        cf=q["CF"],
        tdi=q["TDI"],
        bw=row["BW"],
        age=q["Age"],
        age_group=age_group,
    )


def param_array(patient, names=PARAM_NAMES):
    """Parameters as a flat list."""
    return [patient.params[n] for n in names]


def validate_patient(patient, rtol=1e-6):
    """Raise ValueError listing every check that fails for this patient by at least `rtol` (Relative Tolerance)."""
    p = patient.params
    errors = []
    for n in PARAM_NAMES:
        v = p.get(n)
        if v is None or not math.isfinite(v) or v <= 0:
            errors.append(f"{n} = {v} (must be present, finite and >0)")

    # basal steady state must match the initial states (check data/ReadMe.md)
    checks = {
        "Gpb == Gb * Vg": (p["Gpb"], p["Gb"] * p["Vg"]),
        "Ib == Ipb / Vi": (p["Ib"], p["Ipb"] / p["Vi"]),
        "x0_4 == Gpb": (patient.x0[3], p["Gpb"]),
        "x0_5 == Gtb": (patient.x0[4], p["Gtb"]),
        "x0_6 == Ipb": (patient.x0[5], p["Ipb"]),
        "x0_10 == Ilb": (patient.x0[9], p["Ilb"]),
        "x0_13 == Gpb": (patient.x0[12], p["Gpb"]),
    }
    for label, (a, b) in checks.items():
        if not math.isclose(a, b, rel_tol=rtol):
            errors.append(f"{label}: {a} != {b}")

    if errors:
        raise ValueError(f"{patient.name}: " + "; ".join(errors))


def validate_all():
    """Load and validate every patient."""
    return [load_patient(name) for name in list_patients()]
