"""
filters.py - Filter design, filtering, decimation, and frequency analysis for the gallop DSP chain.

Two families of filters are designed here, each written out step by step so the
numbers in the report can be checked by hand:

* Kaiser-window FIR filters (anti-alias low-pass, blowout high-pass). The window
  method truncates the ideal (sinc) impulse response with a Kaiser window whose
  shape beta and length N follow from the attenuation A and the transition width:
      beta = 0.1102 (A - 8.7)                                  for A > 50 dB
      beta = 0.5842 (A - 21)^0.4 + 0.07886 (A - 21)           for 21 <= A <= 50 dB
      N    = ceil((A - 7.95) / (2.285 * 2 pi * df / fs)) + 1  (rounded up to odd: type I, linear phase)
  The filter delays every frequency by (N - 1) / 2 samples.
* A Butterworth IIR high-pass via the bilinear transform: pre-warp the band edges
  (Omega = 2 fs tan(pi f / fs)), find the order from the edge ratio, place the analog
  poles on a circle, map s -> z with z = (1 + s / 2fs) / (1 - s / 2fs), and group the
  poles into second-order sections (biquads) for numerically safe filtering.

fir_filter, decimate_polyphase, and sos_filter are direct implementations; the
tests compare them with scipy.signal.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import signal


# =============================================================================
# Design containers
# =============================================================================
@dataclass
class FirDesign:
    """A linear-phase (type I) FIR design and the specification it was built to meet."""

    taps: np.ndarray
    fs: float
    kind: str                 # "lowpass" or "highpass"
    pass_hz: float
    stop_hz: float
    atten_db: float
    beta: float
    cutoff_hz: float
    design_atten_db: float = None      # Attenuation the final beta and N were computed for
    formula_numtaps: int = None        # Kaiser's first estimate of N for the spec attenuation
    formula_beta: float = None
    measured_ripple_db: float = None   # Measured on a dense grid after design
    measured_atten_db: float = None

    @property
    def numtaps(self):
        """Return the filter length N."""
        return len(self.taps)

    @property
    def delay_samples(self):
        """Return the constant group delay (N - 1) / 2 in samples."""
        return (self.numtaps - 1) / 2.0

    @property
    def delay_s(self):
        """Return the constant group delay in seconds."""
        return self.delay_samples / self.fs


@dataclass
class IirDesign:
    """A Butterworth high-pass designed by the bilinear transform, kept as second-order sections."""

    sos: np.ndarray
    fs: float
    order: int
    pass_hz: float
    stop_hz: float
    ripple_db: float
    atten_db: float
    cutoff_hz: float          # Digital -3 dB frequency
    analog_cutoff_rad_s: float
    analog_zpk: tuple = field(repr=False)
    digital_zpk: tuple = field(repr=False)


# =============================================================================
# Kaiser-window FIR design
# =============================================================================
def kaiser_beta(atten_db):
    """Return the Kaiser window shape parameter beta for a stopband attenuation in dB."""
    a = float(atten_db)
    if a > 50:
        return 0.1102 * (a - 8.7)
    if a >= 21:
        return 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21)
    return 0.0


def kaiser_length(atten_db, transition_hz, fs):
    """Return the odd Kaiser-window FIR length for an attenuation and transition width."""
    d_omega = 2.0 * math.pi * transition_hz / fs
    n = int(math.ceil((atten_db - 7.95) / (2.285 * d_omega))) + 1
    return n if n % 2 == 1 else n + 1


def ideal_lowpass(numtaps, cutoff_hz, fs):
    """Return the ideal low-pass impulse response, centred on (N - 1) / 2: 2fc/fs * sinc(2fc/fs * n)."""
    n = np.arange(numtaps) - (numtaps - 1) / 2.0
    wc = 2.0 * cutoff_hz / fs
    return wc * np.sinc(wc * n)


def kaiser_window_fir(kind, fs, cutoff_hz, numtaps, beta):
    """Return Kaiser-windowed taps of the ideal low-pass or high-pass with the given cutoff.

    The ideal high-pass is delta[n - M] - h_lp[n] (an all-pass minus a low-pass). The result is
    scaled to unit gain at the centre of its passband: DC for a low-pass, fs/2 for a high-pass.
    """
    ideal = ideal_lowpass(numtaps, cutoff_hz, fs)
    if kind == "highpass":
        ideal = -ideal
        ideal[(numtaps - 1) // 2] += 1.0
    elif kind != "lowpass":
        raise ValueError("kind must be 'lowpass' or 'highpass'")
    h = ideal * np.kaiser(numtaps, beta)
    centre_hz = 0.0 if kind == "lowpass" else fs / 2.0
    return h / abs(fir_response(h, fs, [centre_hz])[0])


def measure_fir(kind, taps, fs, pass_hz, stop_hz, points=8001):
    """Return (max passband deviation dB, min stopband attenuation dB) of FIR taps on a dense grid."""
    f = np.linspace(0.0, fs / 2.0, points)
    return check_spec(db(fir_response(taps, fs, f)), f, kind, pass_hz, stop_hz)


def design_kaiser_fir(kind, fs, pass_hz, stop_hz, atten_db, ripple_db=None, max_iterations=40):
    """Design a type I Kaiser-window FIR low-pass or high-pass that is verified to meet its spec.

    beta and N start from Kaiser's formulas for `atten_db`. Those formulas are estimates, so the
    response is measured on a dense grid and the design attenuation is raised 1 dB at a time until
    the measured stopband attenuation (and passband ripple, if given) meets the specification.
    """
    transition = abs(stop_hz - pass_hz)
    cutoff = 0.5 * (pass_hz + stop_hz)
    design_atten = float(atten_db)
    estimate = (kaiser_length(atten_db, transition, fs), kaiser_beta(atten_db))
    for _ in range(max_iterations):
        numtaps, beta = kaiser_length(design_atten, transition, fs), kaiser_beta(design_atten)
        taps = kaiser_window_fir(kind, fs, cutoff, numtaps, beta)
        ripple, atten = measure_fir(kind, taps, fs, pass_hz, stop_hz)
        if atten >= atten_db and (ripple_db is None or ripple <= ripple_db):
            break
        design_atten += 1.0
    else:
        raise RuntimeError("Kaiser design did not converge; widen the transition band")
    return FirDesign(taps=taps, fs=fs, kind=kind, pass_hz=pass_hz, stop_hz=stop_hz, atten_db=atten_db,
                     beta=beta, cutoff_hz=cutoff, design_atten_db=design_atten,
                     formula_numtaps=estimate[0], formula_beta=estimate[1],
                     measured_ripple_db=ripple, measured_atten_db=atten)


# =============================================================================
# Butterworth high-pass by bilinear transform
# =============================================================================
def prewarp(f_hz, fs):
    """Return the analog frequency (rad/s) that the bilinear transform maps onto f_hz: 2 fs tan(pi f / fs)."""
    return 2.0 * fs * math.tan(math.pi * f_hz / fs)


def butterworth_order(pass_rad_s, stop_rad_s, ripple_db, atten_db):
    """Return the smallest Butterworth order meeting the passband ripple and stopband attenuation.

    For a high-pass, |H(jW)|^2 = 1 / (1 + (Wc / W)^2N), so
    N >= log10((10^(As/10) - 1) / (10^(Ap/10) - 1)) / (2 log10(Wp / Ws)).
    """
    ratio = (10 ** (atten_db / 10) - 1) / (10 ** (ripple_db / 10) - 1)
    return int(math.ceil(math.log10(ratio) / (2.0 * math.log10(pass_rad_s / stop_rad_s))))


def design_butterworth_highpass(fs, pass_hz, stop_hz, ripple_db, atten_db):
    """Design a Butterworth high-pass by pre-warping, analog design, and the bilinear transform.

    The cutoff is placed so the passband edge has exactly `ripple_db` of loss; the stopband
    then has at least `atten_db` of attenuation because the order was rounded up.
    """
    w_pass, w_stop = prewarp(pass_hz, fs), prewarp(stop_hz, fs)
    order = butterworth_order(w_pass, w_stop, ripple_db, atten_db)
    w_cut = w_pass * (10 ** (ripple_db / 10) - 1) ** (1.0 / (2 * order))

    # Analog low-pass prototype poles on the unit circle (left half-plane), then the
    # low-pass -> high-pass transformation s -> Wc / s: poles become Wc / p, N zeros appear at s = 0.
    k = np.arange(order)
    proto_poles = np.exp(1j * math.pi * (2 * k + order + 1) / (2 * order))
    analog_poles = w_cut / proto_poles
    analog_zeros = np.zeros(order, dtype=complex)
    analog_gain = 1.0                       # high-pass gain -> 1 as s -> infinity

    # Bilinear transform s = 2 fs (z - 1) / (z + 1): z = (2fs + s) / (2fs - s).
    two_fs = 2.0 * fs
    digital_poles = (two_fs + analog_poles) / (two_fs - analog_poles)
    digital_zeros = (two_fs + analog_zeros) / (two_fs - analog_zeros)       # all at z = +1
    digital_gain = analog_gain * np.real(np.prod(two_fs - analog_zeros) / np.prod(two_fs - analog_poles))
    sos = signal.zpk2sos(digital_zeros, digital_poles, digital_gain)
    cutoff_hz = fs / math.pi * math.atan(w_cut / two_fs)
    return IirDesign(sos=sos, fs=fs, order=order, pass_hz=pass_hz, stop_hz=stop_hz, ripple_db=ripple_db,
                     atten_db=atten_db, cutoff_hz=cutoff_hz, analog_cutoff_rad_s=w_cut,
                     analog_zpk=(analog_zeros, analog_poles, analog_gain),
                     digital_zpk=(digital_zeros, digital_poles, digital_gain))


# =============================================================================
# Filtering and decimation (direct implementations)
# =============================================================================
def fir_filter(taps, x):
    """Causal FIR filtering, y[n] = sum_k h[k] x[n - k], with zero initial conditions."""
    return np.convolve(np.asarray(x, float), np.asarray(taps, float))[:len(x)]


def decimate_polyphase(taps, x, factor):
    """Filter with `taps` and keep every `factor`-th output, computing only the kept samples.

    Polyphase form: y[m] = sum_p sum_l e_p[l] x_p[m - l], with e_p[l] = h[lM + p] and
    x_p[m] = x[mM - p]. Equivalent to fir_filter(taps, x)[::factor] at 1/factor of the cost.
    """
    x = np.asarray(x, float)
    h = np.asarray(taps, float)
    M = int(factor)
    n_out = (len(x) + M - 1) // M
    y = np.zeros(n_out)
    for p in range(M):
        e_p = h[p::M]
        if e_p.size == 0:
            continue
        # x_p[m] = x[mM - p]; for p > 0 the first sample is x[-p] = 0 (zero initial conditions).
        x_p = x[::M] if p == 0 else np.concatenate(([0.0], x[M - p::M]))
        branch = np.convolve(x_p, e_p)[:n_out]
        y[:len(branch)] += branch
    return y


def sos_filter(sos, x):
    """Filter through cascaded biquads using the transposed direct form II, zero initial state."""
    y = np.asarray(x, float).copy()
    for b0, b1, b2, _, a1, a2 in np.asarray(sos, float):
        s1 = s2 = 0.0
        out = np.empty_like(y)
        for n, xn in enumerate(y):
            yn = b0 * xn + s1
            s1 = b1 * xn - a1 * yn + s2
            s2 = b2 * xn - a2 * yn
            out[n] = yn
        y = out
    return y


# =============================================================================
# Responses
# =============================================================================
def fir_response(taps, fs, freqs_hz):
    """Return the complex frequency response H(f) = sum_n h[n] exp(-j 2 pi f n / fs)."""
    n = np.arange(len(taps))
    return np.exp(-2j * np.pi * np.outer(np.asarray(freqs_hz, float), n) / fs) @ np.asarray(taps, float)


def sos_response(sos, fs, freqs_hz):
    """Return the complex frequency response of cascaded biquads at the given frequencies."""
    z = np.exp(2j * np.pi * np.asarray(freqs_hz, float) / fs)
    h = np.ones_like(z)
    for b0, b1, b2, a0, a1, a2 in np.asarray(sos, float):
        h *= (b0 + b1 / z + b2 / z ** 2) / (a0 + a1 / z + a2 / z ** 2)
    return h


def sos_group_delay_s(sos, fs, freqs_hz):
    """Return the group delay in seconds of cascaded biquads (sum of the sections' delays)."""
    total = np.zeros(len(freqs_hz))
    for section in np.asarray(sos, float):
        _, gd = signal.group_delay((section[:3], section[3:]), w=np.asarray(freqs_hz, float), fs=fs)
        total += gd
    return total / fs


def db(h):
    """Return 20 log10 |h|, floored at -300 dB."""
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))


def check_spec(response_db, freqs_hz, kind, pass_hz, stop_hz):
    """Return (max passband deviation dB, min stopband attenuation dB) measured on a frequency grid."""
    f = np.asarray(freqs_hz)
    if kind == "lowpass":
        passband, stopband = f <= pass_hz, f >= stop_hz
    else:
        passband, stopband = f >= pass_hz, f <= stop_hz
    return float(np.max(np.abs(response_db[passband]))), float(-np.max(response_db[stopband]))


def worst_alias_attenuation_db(taps, fs, factor, out_freqs_hz):
    """For each output frequency, return the smallest attenuation of any input frequency that aliases onto it.

    After decimation by M the new rate is fs/M; input frequencies k*fs/M +/- f (k >= 1, below fs/2)
    all land on output frequency f.
    """
    fs_out = fs / factor
    worst = np.full(len(out_freqs_hz), np.inf)
    for k in range(1, factor + 1):
        for sign in (-1.0, 1.0):
            f_in = k * fs_out + sign * np.asarray(out_freqs_hz, float)
            valid = (f_in > 0) & (f_in <= fs / 2)
            if not np.any(valid):
                continue
            att = -db(fir_response(taps, fs, np.where(valid, f_in, 0.0)))
            worst = np.where(valid, np.minimum(worst, att), worst)
    return worst
