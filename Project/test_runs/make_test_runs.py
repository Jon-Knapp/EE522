"""
make_test_runs.py - Renders the four 120 s test scenarios for the EE 522 DSP pipeline.

Each scenario is a set of config overrides on top of config.py. Results go to
test_runs/<scenario>/ (video.mp4, ground_truth.csv, alert_events.csv, metadata.json, frames/).

Usage (from the Project folder):
    python test_runs/make_test_runs.py            # all four scenarios
    python test_runs/make_test_runs.py S3_kinematic_steps
"""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from gallop_sim.settings import load_config  # noqa: E402
from gallop_sim.simulator import GallopSimulator  # noqa: E402

COMMON = {"DURATION_S": 120.0, "RANDOM_SEED": 42, "OUTPUT_DIR": str(PROJECT / "test_runs")}

# Stepped amplitude envelope for S3: each level is held ~14 s with 1 s transitions, so the
# envelope steps up through the alert threshold (0.75 m) and back down through the clear level (0.5 m).
STEP_ENVELOPE = [(0.0, 0.0), (10.0, 0.0),
                 (11.0, 0.2), (25.0, 0.2),
                 (26.0, 0.4), (40.0, 0.4),
                 (41.0, 0.6), (55.0, 0.6),
                 (56.0, 1.0), (75.0, 1.0),
                 (76.0, 0.6), (90.0, 0.6),
                 (91.0, 0.3), (105.0, 0.3),
                 (106.0, 0.0), (120.0, 0.0)]

SCENARIOS = {
    # Same as: --weather none --no-shake --noise 0 --no-blowout
    "S1_clean": {"WEATHER": "none", "SHAKE_ENABLED": False, "SENSOR_NOISE_STD": 0.0, "BLOWOUT_ENABLED": False},
    # config.py defaults
    "S2_defaults": {},
    # Kinematic model with a stepped envelope (other settings at defaults)
    "S3_kinematic_steps": {"MOTION_MODEL": "kinematic", "KINEMATIC_ENVELOPE": STEP_ENVELOPE},
    # Same as: --shed 95:phase_C
    "S4_ice_shed": {"ICE_SHED_EVENTS": [(95.0, "phase_C")]},
}


def run(name):
    """Render one scenario into test_runs/<name>/."""
    overrides = dict(COMMON, RUN_NAME=name, **SCENARIOS[name])
    GallopSimulator(load_config(overrides)).run()


if __name__ == "__main__":
    for scenario in (sys.argv[1:] or list(SCENARIOS)):
        run(scenario)
