"""
scoring.py - Grades spectral estimates and alerts against the simulator's ground truth.

Truth for each analysis frame is taken over the same span of time the frame's
window covers (delay-compensated): the mean of the simulator's amplitude envelope
(the quantity its alert labels use), and the dominant mode, chosen as the modal
coordinate q_n with the largest RMS in that span. The true frequency is that
mode's predicted frequency from metadata.json.

Alert scoring works on episodes (raise to clear). A true gallop episode is detected
if a detector episode overlaps it, allowing ALERT_MATCH_GRACE_S of slack after it
clears; the delay is detector raise time minus true raise time, both on the wall
clock. A detector episode that overlaps no true gallop episode is a false alarm.
Episodes the simulator raised because of an ice-shedding jump are not gallop
unless the policy flag says otherwise, so a detector alert there is a false alarm.
"""

import numpy as np


def true_episodes(run, conductor, ice_shed_is_gallop=False):
    """Return the conductor's true alert episodes as dicts with t_raise, t_clear, and kind ('gallop' or 'ice_shed')."""
    t_end = float(run.time_s[-1])
    sheds = [float(e["time_s"]) for e in run.events if e["conductor"] == conductor and e["event"] == "ice_shed"]
    episodes, current = [], None
    for event in sorted((e for e in run.events if e["conductor"] == conductor), key=lambda e: float(e["time_s"])):
        t = float(event["time_s"])
        if event["event"] == "raise" and current is None:
            shed = any(abs(t - ts) < 0.5 for ts in sheds)
            current = {"t_raise": t, "t_clear": t_end, "kind": "ice_shed" if shed and not ice_shed_is_gallop else "gallop"}
        elif event["event"] == "clear" and current is not None:
            current["t_clear"] = t
            episodes.append(current)
            current = None
    if current is not None:
        episodes.append(current)
    return episodes


def window_truth(run, conductor, t_centre, window_s):
    """Return (mean true amplitude, dominant true mode, its frequency) over each frame's time span."""
    t = run.time_s
    envelope = run.columns[f"{conductor}_amplitude_m"]
    meta = run.conductor_meta(conductor)
    modes = list(meta["mode_numbers"])
    q = np.vstack([run.columns[f"{conductor}_q{n}_m"] for n in modes])
    amp, mode, freq = (np.full(len(t_centre), np.nan) for _ in range(3))
    for i, tc in enumerate(t_centre):
        sel = np.abs(t - tc) <= window_s / 2.0
        if not np.any(sel):
            continue
        amp[i] = envelope[sel].mean()
        k = int(np.argmax(np.sqrt(np.mean(q[:, sel] ** 2, axis=1))))
        mode[i] = modes[k]
        freq[i] = meta["frequencies_hz"][k]
    return amp, mode, freq


def match_alerts(true_eps, detector_eps, grace_s, t_end):
    """Match detector episodes to true gallop episodes; return (detections, delays, false alarms, matched flags)."""
    gallop = [e for e in true_eps if e["kind"] == "gallop"]
    used = [False] * len(detector_eps)
    delays, detected = [], []
    for true in gallop:
        lo, hi = true["t_raise"], true["t_clear"] + grace_s
        hit = None
        for j, (r, c) in enumerate(detector_eps):
            c = t_end if c is None else c
            if r <= hi and c >= lo:
                used[j] = True
                hit = r if hit is None else min(hit, r)
        detected.append(hit is not None)
        if hit is not None:
            delays.append(hit - true["t_raise"])
    false_alarms = [ep for ep, u in zip(detector_eps, used) if not u]
    return detected, delays, false_alarms


def score_track(track, truth, true_eps, detector_eps, gallop_present_m, grace_s, t_end):
    """Return a dict of frequency, mode, amplitude, and alert metrics for one estimated track."""
    amp_true, mode_true, freq_true = truth
    valid = track.valid & np.isfinite(amp_true)
    galloping = valid & (amp_true >= gallop_present_m)
    quiet = valid & (amp_true < gallop_present_m)
    err = track.amp_modal_m - amp_true
    detected, delays, false_alarms = match_alerts(true_eps, detector_eps, grace_s, t_end)
    n = int(galloping.sum())
    return {
        "frames_scored": int(valid.sum()), "frames_galloping": n,
        "freq_rmse_hz": float(np.sqrt(np.mean((track.freq_hz - freq_true)[galloping] ** 2))) if n else np.nan,
        "freq_median_rel_err_pct": float(np.median(np.abs(track.freq_hz - freq_true)[galloping] / freq_true[galloping]) * 100) if n else np.nan,
        "mode_accuracy_pct": float(np.mean(track.mode[galloping] == mode_true[galloping]) * 100) if n else np.nan,
        "amp_rmse_galloping_m": float(np.sqrt(np.mean(err[galloping] ** 2))) if n else np.nan,
        "amp_bias_galloping_m": float(np.mean(err[galloping])) if n else np.nan,
        "amp_quiet_max_m": float(np.max(track.amp_modal_m[quiet])) if quiet.any() else np.nan,
        "amp_quiet_mean_m": float(np.mean(track.amp_modal_m[quiet])) if quiet.any() else np.nan,
        "true_gallop_alerts": len(detected), "detected": int(sum(detected)),
        "ice_shed_alerts": sum(1 for e in true_eps if e["kind"] == "ice_shed"),
        "mean_delay_s": float(np.mean(delays)) if delays else np.nan,
        "false_alarms": len(false_alarms),
        "false_alarm_times": [round(r, 1) for r, _ in false_alarms],
        "delays_s": [round(d, 1) for d in delays],
    }
