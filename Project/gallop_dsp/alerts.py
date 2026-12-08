"""
alerts.py - Hysteresis alerting on the estimated gallop amplitude.

The alert rises when the estimate reaches the raise level and clears only when it
falls below the lower clear level, so an amplitude hovering near the threshold does
not make the alert chatter. The levels match the simulator's ground-truth labels
(0.75 m raise, 0.50 m clear, semi-amplitude), so detector alerts and true alerts
can be compared event by event. Frames before the filters have settled never
change the alert state.
"""

import numpy as np


def hysteresis(times, values, valid, raise_level, clear_level):
    """Return (state per frame, list of (t_raise, t_clear) episodes); t_clear is None if still active at the end."""
    active = False
    states = np.zeros(len(values), dtype=bool)
    episodes = []
    for i, (t, value, ok) in enumerate(zip(times, values, valid)):
        if ok:
            if not active and value >= raise_level:
                active = True
                episodes.append([float(t), None])
            elif active and value < clear_level:
                active = False
                episodes[-1][1] = float(t)
        states[i] = active
    return states, [tuple(e) for e in episodes]
