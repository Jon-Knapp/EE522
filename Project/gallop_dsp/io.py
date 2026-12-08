"""
io.py - Loads a simulator run folder for the DSP back end.

A run folder (from main.py or test_runs/make_test_runs.py) holds ground_truth.csv,
metadata.json, and alert_events.csv. The pipeline itself only uses what a field
system would have: the pixel tracks, the camera calibration (K, R, t), and the
line data (conductor plane, predicted mode frequencies). The other ground-truth
columns are used only to score results and to explain where errors come from.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RunData:
    """One simulator run: per-frame columns, metadata, alert events, and the frame rate."""

    name: str
    columns: dict
    meta: dict
    events: list
    fs: float

    @property
    def time_s(self):
        """Return the frame times in seconds."""
        return self.columns["time_s"]

    def conductor_meta(self, name):
        """Return the physics metadata (sag, mode frequencies, ...) for one conductor."""
        for entry in self.meta["conductors"]:
            if entry["name"] == name:
                return entry
        raise KeyError(f"Conductor '{name}' not in run '{self.name}'")

    def conductor_config(self, name):
        """Return the conductor's entry from the run's CONDUCTORS setting (attachment position etc.)."""
        for entry in self.meta["config"]["CONDUCTORS"]:
            if entry["name"] == name:
                return entry
        raise KeyError(f"Conductor '{name}' not in run '{self.name}' config")

    def f1_hz(self, name):
        """Return the predicted one-loop (mode 1) frequency of a conductor in Hz."""
        meta = self.conductor_meta(name)
        return float(meta["frequencies_hz"][meta["mode_numbers"].index(1)])


def station_tag(fraction):
    """Return the ground-truth column tag for a span fraction, e.g. 0.25 -> 'x025'."""
    return f"x{int(round(fraction * 100)):03d}"


def load_columns(csv_path):
    """Load a CSV file into a dict of column name -> float numpy array (empty cells become NaN)."""
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        names = reader.fieldnames
    return {name: np.array([float(r[name]) if r[name] != "" else np.nan for r in rows]) for name in names}


def load_run(run_dir):
    """Load ground_truth.csv, metadata.json, and alert_events.csv from a run folder."""
    run_dir = Path(run_dir)
    columns = load_columns(run_dir / "ground_truth.csv")
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    events = []
    events_path = run_dir / "alert_events.csv"
    if events_path.exists():
        with open(events_path, newline="", encoding="utf-8") as handle:
            events = list(csv.DictReader(handle))
    fs = float(meta["config"]["FPS"])
    return RunData(name=run_dir.name, columns=columns, meta=meta, events=events, fs=fs)
