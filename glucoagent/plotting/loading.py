import csv
from pathlib import Path

from glucoagent.loggging.run import read_json


def _convert(text):
    """Turns a CSV text value back into a number, a bool, None or a string"""
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


def _read_rows(path):
    """Rows of a CSV file as a list of dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _to_columns(rows):
    """List of row dicts to `{column: [value per row]}`."""
    if not rows:
        return {}
    return {key: [row[key] for row in rows] for key in rows[0]}


def load_history(run_dir):
    """Training history `{column: [value per episode]}` from `train_episodes.csv`."""
    return _to_columns(_read_rows(Path(run_dir) / "train_episodes.csv"))


def load_eval(run_dir):
    """Loads `run_dir/eval` in the same form `evaluate_agent` returns it.

    Returns:
        results: `{patient: {metrics..., "trace": {column: [..]}, "meals": [row dicts]}}`
        summary: the content of summary.json
    """
    eval_dir = Path(run_dir) / "eval"
    summary = read_json(eval_dir / "summary.json")

    results = {}
    for row in _read_rows(eval_dir / "per_patient.csv"):
        name = row["patient"]
        row["trace"] = _to_columns(_read_rows(eval_dir / "traces" / f"{name}.csv"))
        row["meals"] = _read_rows(eval_dir / "meals" / f"{name}.csv")
        results[name] = row
    return results, summary
