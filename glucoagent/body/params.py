"""
Load and validate the 30 virtual patients from `data/therapy.csv` and `data/vpatient_params.csv`.
"""

from dataclasses import dataclass
from pathlib import Path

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
    # TODO: read csv file and extract float values
    pass


def list_patients():
    """Names of all patients"""
    # TODO: return names from vpatient_params.csv
    pass


def load_patient(name, validate=True):
    """Build a Patient from both CSV files"""
    # TODO: Craete a patient with all the data from both csvs
    pass


def _read_therapy(row, q):
    """Therapy settings"""
    # TODO: basal_u_per_h = u2ss * BW / 6000 * 60
    # TODO: read cr, cf, tdi, age from therapy.csv
    pass


def param_array(patient, names=PARAM_NAMES):
    """Parameters as a flat list."""
    # TODO: [patient.params[n] for n in names]
    pass


def validate_patient(patient, rtol=1e-6):
    """Raise ValueError listing every check that fails for this patient."""
    # TODO: verify every PARAM_NAMES value present, finite and > 0
    pass


def validate_all():
    """Load and validate every patient."""
    # TODO: verify all patients
    pass
