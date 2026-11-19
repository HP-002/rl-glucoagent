import csv
import dataclasses
import json
import math
import shutil
from pathlib import Path

import numpy as np

def make_run_dir(output_dir, run_name):
    if not run_name or not str(run_name).strip():
        raise ValueError("run_name must not be empty")

    output_dir = Path(output_dir).resolve()
    run_dir = (output_dir / run_name).resolve()
    if run_dir.parent != output_dir:
        raise ValueError(f"run_name must be a plain directory name inside {output_dir}: {run_name!r}")

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    return run_dir


def clear_dir(path):
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def to_jsonable(obj):
    """Converts numpy types, paths, tuples and dataclasses to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [to_jsonable(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CsvAppender:
    def __init__(self, path):
        self.path = Path(path)
        self.fieldnames = None

    def append(self, row):
        if self.fieldnames is None:
            self.fieldnames = list(row)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            mode = "w"
        else:
            mode = "a"
        with open(self.path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)   # Raises on unknown columns
            if mode == "w":
                writer.writeheader()
            writer.writerow(row)


class TextAppender:
    def __init__(self, path):
        self.path = Path(path)
        self.started = False

    def append(self, line):
        mode = "a" if self.started else "w"
        self.started = True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, mode, encoding="utf-8") as f:
            f.write(line + "\n")
