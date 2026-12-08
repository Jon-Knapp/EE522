"""
chain.py - The DSP front end: anti-alias, decimate, and reject blowout.

FrontEnd builds the three filters from dsp_config.py and the span's predicted
one-loop frequency f1, then runs a 30 fps displacement signal through

    x[n] (30 Hz) -> anti-alias FIR + decimate by 4 -> x_d[m] (7.5 Hz)
                 -> blowout high-pass, Kaiser FIR   -> y_fir[m]  (linear phase, long delay)
                 -> blowout high-pass, Butterworth  -> y_iir[m]  (short delay, nonlinear phase)

Every stage is linear and time-invariant, so the output error splits exactly into
the filtered error sources: running the same chain on the shake, geometry, and
noise parts of the measurement error (see measurement.py) gives each source's
contribution after filtering. error_budget() does that.
"""

from dataclasses import dataclass

import numpy as np

from . import filters


@dataclass
class ChainOutput:
    """Signals at each stage of the front end, with time axes already shifted by each path's delay."""

    t_in: np.ndarray            # 30 Hz input times
    x_in: np.ndarray
    t_dec: np.ndarray           # 7.5 Hz times, aligned for the anti-alias delay
    x_dec: np.ndarray
    t_fir: np.ndarray           # 7.5 Hz times, aligned for anti-alias + FIR high-pass delay
    y_fir: np.ndarray
    t_iir: np.ndarray           # 7.5 Hz times, aligned for anti-alias + IIR group delay at f_align
    y_iir: np.ndarray


class FrontEnd:
    """Anti-alias/decimation stage plus the two blowout-rejection high-pass designs."""

    def __init__(self, fs, f1_hz, cfg):
        """Design all filters for input rate fs and one-loop frequency f1_hz using settings from cfg."""
        self.fs = float(fs)
        self.factor = int(cfg.DECIMATION_FACTOR)
        self.fs_dec = self.fs / self.factor
        self.f1_hz = float(f1_hz)
        self.antialias = filters.design_kaiser_fir("lowpass", self.fs, cfg.AA_PASS_HZ, cfg.AA_STOP_HZ,
                                                   cfg.AA_ATTEN_DB)
        hp_pass = cfg.HP_PASS_FRACTION * self.f1_hz
        hp_stop = cfg.HP_STOP_FRACTION * self.f1_hz
        self.hp_fir = filters.design_kaiser_fir("highpass", self.fs_dec, hp_pass, hp_stop, cfg.HP_STOP_ATTEN_DB,
                                                 ripple_db=cfg.HP_PASS_RIPPLE_DB)
        self.hp_iir = filters.design_butterworth_highpass(self.fs_dec, hp_pass, hp_stop, cfg.HP_PASS_RIPPLE_DB,
                                                          cfg.HP_STOP_ATTEN_DB)

    def iir_delay_s(self, f_hz):
        """Return the Butterworth high-pass group delay in seconds at frequency f_hz."""
        return float(filters.sos_group_delay_s(self.hp_iir.sos, self.fs_dec, [f_hz])[0])

    def run(self, x, t=None, f_align_hz=None):
        """Run a 30 Hz signal through the chain; time axes are shifted so outputs line up with the input.

        The IIR delay varies with frequency, so its output is aligned using the group delay at
        f_align_hz (default 2 f1, the mode that dominates the default runs).
        """
        x = np.asarray(x, float)
        t = np.arange(len(x)) / self.fs if t is None else np.asarray(t, float)
        f_align = 2.0 * self.f1_hz if f_align_hz is None else f_align_hz
        x_dec = filters.decimate_polyphase(self.antialias.taps, x, self.factor)
        t_dec = t[::self.factor] - self.antialias.delay_s
        y_fir = filters.fir_filter(self.hp_fir.taps, x_dec)
        y_iir = filters.sos_filter(self.hp_iir.sos, x_dec)
        return ChainOutput(t_in=t, x_in=x, t_dec=t_dec, x_dec=x_dec,
                           t_fir=t_dec - self.hp_fir.delay_s, y_fir=y_fir,
                           t_iir=t_dec - self.iir_delay_s(f_align), y_iir=y_iir)

    def settling_s(self):
        """Return how long the FIR path needs to fill its delay lines (start-up transient to skip)."""
        return (self.antialias.numtaps - 1) / self.fs + (self.hp_fir.numtaps - 1) / self.fs_dec

    def path_delay_s(self, path, f_hz=None):
        """Return the total delay of a path ('fir' or 'iir'); the IIR value is taken at f_hz (default 2 f1)."""
        if path == "fir":
            return self.antialias.delay_s + self.hp_fir.delay_s
        return self.antialias.delay_s + self.iir_delay_s(2.0 * self.f1_hz if f_hz is None else f_hz)

    def path_settled_s(self, path, tolerance=0.01):
        """Return the time after start-up when a path's output is trustworthy.

        FIR: both delay lines are full. IIR: the anti-alias line is full and the high-pass step
        response has decayed below `tolerance` for good.
        """
        if path == "fir":
            return self.settling_s()
        step = filters.sos_filter(self.hp_iir.sos, np.ones(int(120 * self.fs_dec)))
        above = np.flatnonzero(np.abs(step) >= tolerance)
        tail = (above[-1] + 1) / self.fs_dec if above.size else 0.0
        return (self.antialias.numtaps - 1) / self.fs + tail

    def path_output(self, chain_output, path):
        """Return (signal, wall-clock time of its first sample) for one path of a ChainOutput."""
        return getattr(chain_output, f"y_{path}"), float(chain_output.t_in[0])


def rms(x):
    """Return the root-mean-square value of an array (NaN-safe)."""
    return float(np.sqrt(np.nanmean(np.square(x))))


def error_budget(front_end, measurement, window_s):
    """Return per-source RMS error (m) after the chain, for both high-pass designs, over a time window.

    The reference is the chain applied to the true displacement, i.e. what a perfect camera would
    give after the same filters. Linearity makes the total error the sum of the source errors.
    """
    start, stop = window_s
    sources = {"shake": measurement.error_shake_m, "geometry": measurement.error_geometry_m,
               "noise": measurement.error_noise_m}
    truth = front_end.run(measurement.true_dz_m, measurement.time_s)
    total = front_end.run(measurement.displacement_m, measurement.time_s)
    result = {}
    for path in ("fir", "iir"):
        t = getattr(truth, f"t_{path}")
        mask = (t >= start) & (t <= stop)
        reference = getattr(truth, f"y_{path}")
        entry = {"signal_rms_m": rms(reference[mask]),
                 "total_error_rms_m": rms((getattr(total, f"y_{path}") - reference)[mask])}
        for name, err in sources.items():
            entry[f"{name}_error_rms_m"] = rms(getattr(front_end.run(err, measurement.time_s), f"y_{path}")[mask])
        entry["snr_db"] = 20 * np.log10(entry["signal_rms_m"] / max(entry["total_error_rms_m"], 1e-12))
        result[path] = entry
    return result
