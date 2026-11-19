import csv
from pathlib import Path
from glucoagent.loggging.run import read_json

def _convert(text):
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text

def _read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _convert(v) for k, v in row.items()} for row in csv.DictReader(f)]

def _to_columns(rows):
    if not rows:
        return {}
    return {key: [row[key] for row in rows] for key in rows[0]}

def load_history(run_dir):
    return _to_columns(_read_rows(Path(run_dir) / "train_episodes.csv"))

def load_eval(run_dir):
    eval_dir = Path(run_dir) / "eval"
    summary = read_json(eval_dir / "summary.json")

    results = {}
    for row in _read_rows(eval_dir / "per_patient.csv"):
        name = row["patient"]
        row["trace"] = _to_columns(_read_rows(eval_dir / "traces" / f"{name}.csv"))
        row["meals"] = _read_rows(eval_dir / "meals" / f"{name}.csv")
        results[name] = row
    return results, summary