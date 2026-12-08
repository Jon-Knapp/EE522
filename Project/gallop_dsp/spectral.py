"""
spectral.py - Short-time Fourier analysis of the band-limited displacement signal.

Each analysis frame takes the last STFT_WINDOW_S seconds of the high-passed 7.5 Hz
signal, multiplies by a Hann window, and finds the strongest spectral peak in the
galloping search band [0.6 f1, 3.5 f1]:

1. Coarse search on a zero-padded FFT (NFFT points, bin spacing fs / NFFT).
2. Frequency refinement by fitting a parabola through the log-magnitude of the
   peak bin and its two neighbours; the vertex gives a sub-bin offset
       p = 0.5 (a - c) / (a - 2b + c),   f = (k + p) fs / NFFT.
3. Amplitude from the windowed DTFT evaluated exactly at the refined frequency,
       A = 2 |X(f)| / sum(w[n]),
   which removes the scalloping loss of reading the nearest FFT bin.
4. Mode number n = round(f / f1) (taut-string modes are multiples of f1), and the
   conductor's modal amplitude A / |sin(n pi x)|, where x is the tracked point's span
   fraction. That is the quantity the simulator's alert labels use for one active mode.

Estimates are causal: a frame's estimate exists only once its last sample has
arrived, so each frame carries the wall-clock time it becomes available as well as
the delay-compensated time of its window centre (for comparing with ground truth).

welch_psd() averages modified periodograms of overlapping Hann-windowed segments
to give a smoothed PSD estimate.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Track:
    """Per-frame spectral estimates for one signal."""

    t_available: np.ndarray     # Wall-clock time each estimate becomes available (end of its window), s
    t_centre: np.ndarray        # Delay-compensated time of the window centre, s (aligns with ground truth)
    freq_hz: np.ndarray
    amp_station_m: np.ndarray   # Sinusoid semi-amplitude at the tracked point
    mode: np.ndarray            # Estimated loop count n
    amp_modal_m: np.ndarray     # Conductor amplitude estimate A / |sin(n pi x)| (what the alert uses)
    valid: np.ndarray           # False for frames that start before the filters have settled
    window_s: float
    spectrogram_db: np.ndarray  # Frames x frequencies, 10 log10 |X|^2 (for plotting)
    spectrogram_hz: np.ndarray


def parabolic_offset(a, b, c):
    """Return the sub-bin offset of the vertex of the parabola through (-1, a), (0, b), (1, c)."""
    denom = a - 2.0 * b + c
    return 0.0 if denom == 0 else 0.5 * (a - c) / denom


def windowed_dtft(xw, f_hz, fs):
    """Return the DTFT of an already-windowed segment at one frequency: sum_n xw[n] exp(-j 2 pi f n / fs)."""
    n = np.arange(len(xw))
    return np.sum(xw * np.exp(-2j * np.pi * f_hz * n / fs))


def estimate_peak(segment, fs, window, nfft, f_lo, f_hi):
    """Return (frequency, amplitude, power spectrum) of the strongest peak of one frame in [f_lo, f_hi]."""
    xw = segment * window
    spectrum = np.fft.rfft(xw, nfft)
    power = np.abs(spectrum) ** 2
    freqs = np.arange(len(spectrum)) * fs / nfft
    band = np.flatnonzero((freqs >= f_lo) & (freqs <= f_hi))
    k = band[np.argmax(power[band])]
    if 0 < k < len(power) - 1:
        log_mag = 10.0 * np.log10(np.maximum(power[k - 1:k + 2], 1e-300))
        k_hat = k + parabolic_offset(*log_mag)
    else:
        k_hat = float(k)
    f_hat = k_hat * fs / nfft
    amplitude = 2.0 * np.abs(windowed_dtft(xw, f_hat, fs)) / np.sum(window)
    return f_hat, amplitude, power


def analyze(y, fs, t_start, delay_s, f1_hz, station_fraction, window_s, overlap, nfft,
            search=(0.6, 3.5), max_mode=3, settled_s=0.0):
    """Run the frame-by-frame peak estimator over a 7.5 Hz signal and return a Track.

    `t_start` is the wall-clock time of y[0], `delay_s` the filter delay used to align window
    centres with ground truth, and `settled_s` the wall-clock time before which frames are invalid.
    """
    y = np.asarray(y, float)
    n_win = int(round(window_s * fs))
    hop = max(1, int(round(n_win * (1.0 - overlap))))
    window = np.hanning(n_win)
    f_lo, f_hi = search[0] * f1_hz, search[1] * f1_hz
    starts = np.arange(0, len(y) - n_win + 1, hop)
    rows = []
    for s in starts:
        f_hat, amp, power = estimate_peak(y[s:s + n_win], fs, window, nfft, f_lo, f_hi)
        rows.append((f_hat, amp, power))
    freq = np.array([r[0] for r in rows])
    amp = np.array([r[1] for r in rows])
    mode = np.clip(np.rint(freq / f1_hz), 1, max_mode).astype(int)
    shape = np.maximum(np.abs(np.sin(mode * np.pi * station_fraction)), 0.2)
    t_first = t_start + starts / fs
    power = np.array([r[2] for r in rows])
    return Track(t_available=t_first + (n_win - 1) / fs,
                 t_centre=t_first + (n_win - 1) / (2.0 * fs) - delay_s,
                 freq_hz=freq, amp_station_m=amp, mode=mode, amp_modal_m=amp / shape,
                 valid=t_first >= settled_s, window_s=window_s,
                 spectrogram_db=10.0 * np.log10(np.maximum(power, 1e-20)),
                 spectrogram_hz=np.arange(power.shape[1]) * fs / nfft)


def welch_psd(x, fs, segment_s, overlap=0.5):
    """Return (frequencies, one-sided PSD) by averaging Hann-windowed periodograms of overlapping segments.

    Each segment's periodogram is |X[k]|^2 / (fs * sum w^2), doubled except at DC and Nyquist.
    """
    x = np.asarray(x, float)
    n_seg = min(len(x), int(round(segment_s * fs)))
    hop = max(1, int(round(n_seg * (1.0 - overlap))))
    window = np.hanning(n_seg + 1)[:-1]     # periodic Hann, as used for spectral averaging
    scale = 1.0 / (fs * np.sum(window ** 2))
    starts = np.arange(0, len(x) - n_seg + 1, hop)
    psd = np.zeros(n_seg // 2 + 1)
    for s in starts:
        psd += np.abs(np.fft.rfft(x[s:s + n_seg] * window)) ** 2
    psd *= scale / len(starts)
    psd[1:-1 if n_seg % 2 == 0 else None] *= 2.0
    return np.arange(len(psd)) * fs / n_seg, psd
