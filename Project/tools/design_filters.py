"""
design_filters.py - Designs the gallop DSP front-end filters and produces the supporting figures.

Builds the anti-alias FIR, the polyphase decimator, and the two blowout-rejection
high-pass filters (Kaiser FIR and Butterworth IIR) from dsp_config.py and the
span's one-loop frequency, verifies each against its specification, runs the
chain on every test scenario, and writes to figures/filter_design/:

    fig01_input_signal.png       what the measured signal contains (gallop, blowout, shake, noise)
    fig02_input_spectrum.png     where each part sits in frequency; every spec edge drawn on it
    fig03_antialias_design.png   anti-alias taps, Kaiser window, magnitude vs spec, passband ripple
    fig04_aliasing_map.png       which input frequencies fold where after decimating by 4
    fig05_decimation_check.png   signal before/after decimation in time and frequency
    fig06_highpass_magnitude.png FIR vs IIR blowout filters against the spec mask
    fig07_delay_and_step.png     group delay and step response: the latency trade-off
    fig08_pole_zero.png          Butterworth poles: analog s-plane -> bilinear transform -> z-plane
    fig09_filter_outputs.png     chain output vs truth, without shake (S1) and with shake (S2)
    fig10_shake_limit.png        error budget: why temporal filtering cannot remove camera shake
    design_summary.md / .json    every design number, measured performance, and the error budget

Usage (from the Project folder):
    python tools/design_filters.py
    python tools/design_filters.py --runs-dir test_runs --out figures/filter_design
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import dsp_config as cfg  # noqa: E402
from gallop_dsp import filters  # noqa: E402
from gallop_dsp.chain import FrontEnd, error_budget, rms  # noqa: E402
from gallop_dsp.io import load_run  # noqa: E402
from gallop_dsp.measurement import measure  # noqa: E402

# Categorical colours (fixed order) and text inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, MASK = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
TRUTH = INK
SOURCE_COLOURS = {"gallop": BLUE, "geometry": ORANGE, "shake": VIOLET, "noise": "#8c8c8c"}
SOURCE_LABELS = {"gallop": "True gallop displacement", "geometry": "Blowout and geometry error",
                 "shake": "Camera-shake error", "noise": "Localization noise"}

GALLOP_WINDOW_S = (80.0, 100.0)    # Peak gallop in the default wind schedule (scoring window)
FULL_WINDOW_S = (30.0, 115.0)      # Everything after the filters have settled


def setup_matplotlib():
    """Use a non-interactive backend and quiet, report-friendly defaults."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.edgecolor": "#bdbdbd", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.6, "figure.dpi": 100, "savefig.bbox": "tight"})
    return plt


def welch_psd(x, fs, seconds=64.0):
    """Return a Welch PSD (Hann window, 50 % overlap) with segments of the given length."""
    from scipy import signal
    nper = min(len(x), int(seconds * fs))
    return signal.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, detrend=False)


def mark_freqs(ax, f1, label=True, ymax_frac=0.97):
    """Draw dashed lines at the first three mode frequencies, labelled f1-f3."""
    for k in (1, 2, 3):
        ax.axvline(k * f1, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        if label:
            ax.text(k * f1, ymax_frac, f" f{k}", transform=ax.get_xaxis_transform(), color=INK2,
                    fontsize=8.5, va="top", ha="left")


def save(fig, out_dir, name, dpi):
    """Save a figure as PNG and close it."""
    path = out_dir / name
    fig.savefig(path, dpi=dpi)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


# =============================================================================
# Figures
# =============================================================================
def fig_input_signal(plt, run, m, out, dpi):
    """Fig 1: the measured displacement and the parts it is made of, against time."""
    t = m.time_s
    fig, axes = plt.subplots(4, 1, figsize=(10, 8.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1, 1, 0.7]})
    ax = axes[0]
    ax.plot(t, m.displacement_m, color="#9e9e9e", lw=0.8, label="Measured x[n] (from pixels)")
    ax.plot(t, m.true_dz_m, color=BLUE, lw=1.1, label=SOURCE_LABELS["gallop"])
    ax.set_ylabel("Height change (m)")
    ax.set_title(f"(a) Measured signal vs truth: {m.conductor} at {int(m.station[1:])} % of span, {run.name}")
    ax.legend(loc="upper left", ncol=2)
    for ax, key, title in ((axes[1], "geometry", "(b) Blowout and geometry error: slow swing of the span about its chord"),
                           (axes[2], "shake", f"(c) Camera-shake error (1 px = {m.metres_per_px:.3f} m at this point)")):
        ax.plot(t, getattr(m, f"error_{key}_m"), color=SOURCE_COLOURS[key], lw=0.9)
        ax.set_ylabel("Error (m)")
        ax.set_title(title)
    ax = axes[3]
    ax.plot(t, run.columns["wind_ms"], color=INK2, lw=1.0)
    ax.set_ylabel("Wind (m/s)")
    ax.set_xlabel("Time (s)")
    ax.set_title("(d) 10 m reference wind: drives gallop, blowout, and camera shake alike")
    fig.suptitle("Fig. 1  What the camera measures: x[n] = gallop + blowout/geometry + shake + noise",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig01_input_signal.png", dpi)


def fig_input_spectrum(plt, m, fe, out, dpi):
    """Fig 2: PSD of each part of the measured signal, with every design edge marked."""
    fs = m.fs
    fig, ax = plt.subplots(figsize=(10, 5.6))
    parts = (("gallop", m.true_dz_m), ("geometry", m.error_geometry_m - np.mean(m.error_geometry_m)),
             ("shake", m.error_shake_m), ("noise", m.error_noise_m))
    for key, x in parts:
        f, p = welch_psd(x, fs)
        ax.loglog(f[1:], p[1:], color=SOURCE_COLOURS[key], label=SOURCE_LABELS[key],
                  lw=1.8 if key in ("gallop", "shake") else 1.3)
    ax.set_xlim(0.01, fs / 2)
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(lo, 1e-9), hi * 300)
    hp, aa = fe.hp_fir, fe.antialias
    ax.axvspan(0.01, hp.stop_hz, color=ORANGE, alpha=0.08, lw=0)
    ax.axvspan(hp.stop_hz, hp.pass_hz, color=MASK, alpha=0.45, lw=0)
    ax.axvspan(aa.pass_hz, fs / 2, color=MASK, alpha=0.45, lw=0)
    edges = ((hp.stop_hz, f"HP stop\n{hp.stop_hz:.3f} Hz", "center", 0.03),
             (hp.pass_hz, f"HP pass\n{hp.pass_hz:.3f} Hz", "center", 0.03),
             (aa.pass_hz, f"AA pass\n{aa.pass_hz:.1f} Hz ", "right", 0.03),
             (fe.fs_dec / 2, f"new Nyquist\n{fe.fs_dec / 2:.2f} Hz", "center", 0.17),
             (aa.stop_hz, f" AA stop\n {aa.stop_hz:.1f} Hz", "left", 0.03))
    for x, text, ha, y in edges:
        ax.axvline(x, color=INK, lw=0.9)
        ax.text(x, y, text, transform=ax.get_xaxis_transform(), fontsize=8, ha=ha, va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    mark_freqs(ax, fe.f1_hz)
    corner = 1.0 / (2 * math.pi * float(cfg_value("SHAKE_TIMESCALE_S", m)))
    ax.annotate(f"shake spectrum corner\n1/(2πτ) = {corner:.2f} Hz", xy=(corner, np.interp(corner, *welch_psd(m.error_shake_m, fs)[:2])),
                xytext=(1.3, 3.0), arrowprops={"arrowstyle": "->", "color": INK2}, fontsize=8.5, color=INK2)
    ax.text(0.012, 0.9, "blowout\nstopband", transform=ax.get_xaxis_transform(), color=ORANGE, fontsize=8.5)
    ax.text(0.5, 0.84, "galloping band (passband)", transform=ax.get_xaxis_transform(), color=BLUE, fontsize=8.5,
            ha="center")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (m²/Hz)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12))
    ax.set_title("Fig. 2  Where each part of the signal lives in frequency (Welch PSD, 64 s Hann segments)")
    fig.tight_layout()
    return save(fig, out, "fig02_input_spectrum.png", dpi)


_RUN_FOR_CFG = {}


def cfg_value(name, m):
    """Return a simulator setting from the run being plotted (stored when the run is loaded)."""
    return _RUN_FOR_CFG["run"].meta["config"][name]


def fig_antialias(plt, fe, out, dpi):
    """Fig 3: anti-alias FIR taps, its Kaiser window, magnitude against the spec, and passband ripple."""
    aa = fe.antialias
    n = np.arange(aa.numtaps)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1.4, 1]})
    ax = axes[0]
    window = np.kaiser(aa.numtaps, aa.beta)
    ax.plot(n, window * aa.taps.max(), color=ORANGE, lw=1.2, label=f"Kaiser window (β = {aa.beta:.2f}), scaled")
    ax.vlines(n, 0, aa.taps, color=BLUE, lw=1.0)
    ax.plot(n, aa.taps, "o", color=BLUE, ms=2.8, label=f"h[n], N = {aa.numtaps}")
    ax.axvline((aa.numtaps - 1) / 2, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("n (samples at 30 Hz)")
    ax.set_title("(a) Impulse response = sinc × window")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    f = np.linspace(0, aa.fs / 2, 6001)
    r = filters.db(filters.fir_response(aa.taps, aa.fs, f))
    ax.fill_between([aa.stop_hz, aa.fs / 2], -aa.atten_db, 10, color=MASK, alpha=0.6, lw=0, label="Forbidden (spec)")
    ax.plot(f, r, color=BLUE)
    ax.axhline(-aa.atten_db, color=INK, lw=0.9, ls="--")
    ax.text(aa.fs / 2, -aa.atten_db + 2, f"spec: ≤ −{aa.atten_db:.0f} dB above {aa.stop_hz} Hz   ",
            ha="right", fontsize=8.5)
    ax.text(aa.fs / 2, -aa.atten_db - 9, f"measured: −{aa.measured_atten_db:.1f} dB   ", ha="right",
            fontsize=8.5, color=BLUE)
    ax.set_ylim(-120, 8)
    ax.set_xlim(0, aa.fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|H| (dB)")
    ax.set_title(f"(b) Magnitude: pass 0–{aa.pass_hz} Hz, stop ≥ {aa.stop_hz} Hz")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[2]
    fp = np.linspace(0, aa.pass_hz, 2001)
    rp = filters.db(filters.fir_response(aa.taps, aa.fs, fp))
    ax.plot(fp, rp * 1000, color=BLUE)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|H| (millidecibels)")
    ax.set_title(f"(c) Passband ripple ±{aa.measured_ripple_db * 1000:.1f} mdB")
    fig.suptitle(f"Fig. 3  Anti-alias low-pass: Kaiser window, N = {aa.numtaps} taps, delay {aa.delay_samples:.0f} samples = "
                 f"{aa.delay_s:.2f} s", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig03_antialias_design.png", dpi)


def fig_aliasing(plt, fe, out, dpi):
    """Fig 4: where every input frequency lands after decimation by 4, and the worst alias attenuation."""
    aa, M = fe.antialias, fe.factor
    fs, fs_out = aa.fs, fe.fs_dec
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6))
    ax = axes[0]
    f = np.linspace(0, fs / 2, 6001)
    ax.plot(f, filters.db(filters.fir_response(aa.taps, fs, f)), color=BLUE, label="Anti-alias |H(f)|")
    regions = [(0, aa.pass_hz, BLUE, "kept:\ngallop band"), (aa.pass_hz, fs_out / 2, MASK, "kept: transition"),
               (fs_out / 2, aa.stop_hz, YELLOW, "folds onto 3.0–3.75 Hz"),
               (aa.stop_hz, fs / 2, ORANGE, "folds onto 0–3.75 Hz\nbut ≥ 60 dB down")]
    for lo, hi, colour, text in regions:
        ax.axvspan(lo, hi, color=colour, alpha=0.12, lw=0)
        narrow = hi - lo < 1.0
        ax.text((lo + hi) / 2, -62 if narrow else -112, text, ha="center", va="center" if narrow else "bottom", fontsize=8,
                rotation=90 if narrow else 0,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})
    for k in range(1, 2 * M):
        ax.axvline(k * fs_out / 2, color=INK2, lw=0.7, ls=":")
    ax.set_xlim(0, fs / 2)
    ax.set_ylim(-115, 8)
    ax.set_ylabel("|H| (dB)")
    ax.set_xlabel("Input frequency at 30 Hz (Hz); dotted lines: folding frequencies k · 3.75 Hz")
    ax.set_title("(a) Decimating 30 → 7.5 Hz folds the spectrum at multiples of 3.75 Hz")
    ax = axes[1]
    fo = np.linspace(0, fs_out / 2, 1501)
    worst = filters.worst_alias_attenuation_db(aa.taps, fs, M, fo)
    ax.axvspan(0.08, aa.pass_hz, color=BLUE, alpha=0.08, lw=0)
    ax.plot(fo, worst, color=BLUE)
    ax.axhline(aa.atten_db, color=INK, lw=0.9, ls="--")
    ax.text(0.1, aa.atten_db + 2, f"spec {aa.atten_db:.0f} dB", fontsize=8.5)
    inband = worst[fo <= aa.pass_hz].min()
    ax.text(1.5, inband - 8, f"worst alias inside 0–3 Hz: {inband:.1f} dB down", ha="center", color=BLUE, fontsize=9)
    ax.set_xlim(0, fs_out / 2)
    ax.set_ylim(0, max(120, worst[np.isfinite(worst)].max() + 5))
    ax.set_xlabel("Output frequency after decimation (Hz)")
    ax.set_ylabel("Worst alias attenuation (dB)")
    ax.set_title("(b) For each output frequency, the weakest attenuation of any input frequency that folds onto it")
    fig.suptitle("Fig. 4  Aliasing map: why the stop edge can be 4.5 Hz instead of 3.75 Hz",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig04_aliasing_map.png", dpi)


def fig_decimation(plt, m, fe, out, dpi):
    """Fig 5: the signal before and after anti-alias filtering and decimation."""
    chain = fe.run(m.displacement_m, m.time_s)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    t0, t1 = 84.0, 92.0
    sel = (chain.t_in >= t0) & (chain.t_in <= t1)
    ax.plot(chain.t_in[sel], chain.x_in[sel], ".", color="#9e9e9e", ms=3, label="x[n] at 30 Hz")
    seld = (chain.t_dec >= t0) & (chain.t_dec <= t1)
    ax.plot(chain.t_dec[seld], chain.x_dec[seld], "-o", color=BLUE, ms=4, lw=1.2,
            label=f"x_d[m] at 7.5 Hz (shifted back {fe.antialias.delay_s:.2f} s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (m)")
    ax.set_title("(a) Every 4th filtered sample kept; noise above 3 Hz smoothed out")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    f30, p30 = welch_psd(chain.x_in, fe.fs)
    f7, p7 = welch_psd(chain.x_dec, fe.fs_dec)
    ax.semilogy(f30, p30, color="#9e9e9e", label="before (30 Hz)")
    ax.semilogy(f7, p7, color=BLUE, label="after (7.5 Hz)")
    ax.set_xlim(0, fe.fs / 2)
    ax.axvline(fe.fs_dec / 2, color=INK, lw=0.9)
    ax.text(fe.fs_dec / 2, 0.97, " new Nyquist", transform=ax.get_xaxis_transform(), fontsize=8.5, va="top")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (m²/Hz)")
    ax.set_title("(b) Spectrum identical below 3 Hz")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Fig. 5  Anti-alias filter + decimate by 4 on the S2 signal", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig05_decimation_check.png", dpi)


def fig_highpass_magnitude(plt, fe, out, dpi):
    """Fig 6: FIR and IIR blowout high-pass magnitude responses against the spec mask."""
    fir, iir = fe.hp_fir, fe.hp_iir
    fs = fe.fs_dec
    f = np.logspace(np.log10(0.004), np.log10(fs / 2), 4000)
    r_fir = filters.db(filters.fir_response(fir.taps, fs, f))
    r_iir = filters.db(filters.sos_response(iir.sos, fs, f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.fill_between([f[0], fir.stop_hz], -fir.atten_db, 10, color=MASK, alpha=0.6, lw=0, label="Forbidden (spec)")
    ax.fill_between([fir.pass_hz, fs / 2], -150, -cfg.HP_PASS_RIPPLE_DB, color=MASK, alpha=0.35, lw=0)
    ax.semilogx(f, r_fir, color=BLUE, label=f"Kaiser FIR, N = {fir.numtaps}")
    ax.semilogx(f, r_iir, color=ORANGE, label=f"Butterworth IIR, order {iir.order}")
    mark_freqs(ax, fe.f1_hz)
    ax.set_xlim(f[0], fs / 2)
    ax.set_ylim(-100, 8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|H| (dB)")
    ax.set_title(f"(a) Stop ≤ {fir.stop_hz:.3f} Hz (0.2 f1) at ≥ {fir.atten_db:.0f} dB;  "
                 f"pass ≥ {fir.pass_hz:.3f} Hz (0.6 f1)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax = axes[1]
    sel = f >= 0.08
    ax.fill_between([fir.pass_hz, fs / 2], -2, -cfg.HP_PASS_RIPPLE_DB, color=MASK, alpha=0.6, lw=0)
    ax.semilogx(f[sel], r_fir[sel], color=BLUE)
    ax.semilogx(f[sel], r_iir[sel], color=ORANGE)
    ax.axvline(fir.pass_hz, color=INK, lw=0.8)
    mark_freqs(ax, fe.f1_hz)
    ax.set_ylim(-1.5, 0.3)
    ax.set_xlim(0.08, fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|H| (dB)")
    ax.set_title(f"(b) Passband: FIR ripple {fir.measured_ripple_db:.3f} dB, IIR ≤ {iir.ripple_db} dB")
    fig.suptitle("Fig. 6  Blowout-rejection high-pass: both designs meet the same spec",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig06_highpass_magnitude.png", dpi)


def fig_delay_and_step(plt, fe, out, dpi):
    """Fig 7: group delay of both high-pass designs and their step responses (the latency trade-off)."""
    fir, iir = fe.hp_fir, fe.hp_iir
    fs = fe.fs_dec
    f = np.logspace(np.log10(0.1), np.log10(fs / 2 * 0.98), 800)
    gd_iir = filters.sos_group_delay_s(iir.sos, fs, f)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.semilogx(f, np.full_like(f, fir.delay_s), color=BLUE, label=f"Kaiser FIR: constant {fir.delay_s:.2f} s")
    ax.semilogx(f, gd_iir, color=ORANGE, label="Butterworth IIR: frequency-dependent")
    mark_freqs(ax, fe.f1_hz)
    for k in (1, 2, 3):
        d = fe.iir_delay_s(k * fe.f1_hz)
        ax.plot(k * fe.f1_hz, d, "o", color=ORANGE, ms=6, mec="white", mew=1.5)
        ax.text(k * fe.f1_hz * 1.05, d + 0.5, f"{d:.2f} s", color=ORANGE, fontsize=8.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Group delay (s)")
    ax.set_ylim(0, fir.delay_s * 1.25)
    ax.set_title("(a) Group delay: how late each frequency comes out")
    ax.legend(loc="center right", fontsize=8.5)
    ax = axes[1]
    n = np.arange(int(40 * fs))
    step = np.ones(len(n))
    ax.plot(n / fs, filters.fir_filter(fir.taps, step), color=BLUE, label="Kaiser FIR")
    ax.plot(n / fs, filters.sos_filter(iir.sos, step), color=ORANGE, label="Butterworth IIR")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Time after a 1 m step (s)")
    ax.set_ylabel("Output (m)")
    ax.set_title("(b) Step response: a sudden 1 m shift (e.g. ice shedding)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Fig. 7  Latency trade-off: FIR is distortion-free but late; IIR is fast but bends the phase",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig07_delay_and_step.png", dpi)


def fig_pole_zero(plt, fe, out, dpi):
    """Fig 8: Butterworth design path: analog poles, bilinear transform, digital poles and zeros."""
    iir = fe.hp_iir
    za, pa, _ = iir.analog_zpk
    zd, pd, _ = iir.digital_zpk
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    ax = axes[0]
    wc = iir.analog_cutoff_rad_s
    theta = np.linspace(np.pi / 2, 3 * np.pi / 2, 200)
    ax.plot(wc * np.cos(theta), wc * np.sin(theta), color=INK2, lw=0.8, ls="--")
    ax.plot(pa.real, pa.imag, "x", color=ORANGE, ms=9, mew=2, label="poles")
    ax.plot([0], [0], "o", color=BLUE, ms=9, mfc="none", mew=2, label=f"{iir.order} zeros at s = 0")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlim(-1.3 * wc, 0.95 * wc)
    ax.set_ylim(-1.2 * wc, 1.2 * wc)
    ax.set_xlabel("σ (rad/s)")
    ax.set_ylabel("jΩ (rad/s)")
    ax.set_title(f"(a) Analog s-plane: poles on a circle,\nΩc = {wc:.3f} rad/s (pre-warped)")
    ax.legend(loc="upper right", fontsize=8)
    for ax, zoom in ((axes[1], False), (axes[2], True)):
        circle = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(circle), np.sin(circle), color=INK2, lw=0.9)
        ax.plot(pd.real, pd.imag, "x", color=ORANGE, ms=9, mew=2, label="poles")
        ax.plot(zd.real, zd.imag, "o", color=BLUE, ms=9, mfc="none", mew=2, label=f"{iir.order} zeros at z = 1")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_aspect("equal")
        ax.set_xlabel("Re z")
        ax.set_ylabel("Im z")
        if zoom:
            r = np.abs(pd).max()
            ax.set_xlim(0.80, 1.04)
            ax.set_ylim(-0.12, 0.12)
            ax.set_title(f"(c) Zoom near z = 1: largest |pole| = {r:.4f}\n(inside the unit circle: stable)")
        else:
            ax.set_xlim(-1.15, 1.15)
            ax.set_ylim(-1.15, 1.15)
            ax.set_title("(b) z-plane after z = (2fs + s)/(2fs − s)\njΩ axis → unit circle, s = 0 → z = 1")
            ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Fig. 8  Butterworth high-pass, order {iir.order}: from analog prototype to digital filter",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig08_pole_zero.png", dpi)


def fig_filter_outputs(plt, fe, measurements, out, dpi):
    """Fig 9: chain output vs filtered truth without shake (S1) and with shake (S2)."""
    rows = [("S1_clean", "fir"), ("S2_defaults", "fir"), ("S2_defaults", "iir")]
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 7.6), sharex=True, sharey=True)
    for ax, (name, path) in zip(axes, rows):
        m = measurements[name]
        truth = fe.run(m.true_dz_m, m.time_s)
        out_sig = fe.run(m.displacement_m, m.time_s)
        t, y = getattr(out_sig, f"t_{path}"), getattr(out_sig, f"y_{path}")
        tt, yt = getattr(truth, f"t_{path}"), getattr(truth, f"y_{path}")
        colour = BLUE if path == "fir" else ORANGE
        ax.plot(t, y, color=colour, lw=1.1, label=f"chain output ({'Kaiser FIR' if path == 'fir' else 'Butterworth IIR'})")
        ax.plot(tt, yt, color=TRUTH, lw=0.9, label="same chain applied to the true displacement")
        sel = (t >= GALLOP_WINDOW_S[0]) & (t <= GALLOP_WINDOW_S[1])
        err = rms((y - yt)[sel])
        ax.set_title(f"{name}, {'FIR' if path == 'fir' else 'IIR'} path: RMS error {err:.3f} m during peak gallop "
                     f"({GALLOP_WINDOW_S[0]:.0f}–{GALLOP_WINDOW_S[1]:.0f} s)")
        ax.set_ylabel("Displacement (m)")
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    axes[-1].set_xlim(20, 118)
    axes[-1].set_xlabel("Time (s), shifted back by each path's delay")
    fig.suptitle("Fig. 9  Without shake (S1) the output tracks the truth; with shake (S2) the shake passes straight through",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig09_filter_outputs.png", dpi)


def fig_shake_limit(plt, fe, measurements, budgets, out, dpi):
    """Fig 10: error budget after the chain, showing camera shake as the limiting error."""
    m = measurements[cfg.DESIGN_SCENARIO]
    fig = plt.figure(figsize=(12, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax = fig.add_subplot(grid[0, 0])
    for key, x in (("gallop", m.true_dz_m), ("shake", m.error_shake_m), ("geometry", m.error_geometry_m),
                   ("noise", m.error_noise_m)):
        y = fe.run(x, m.time_s).y_fir
        f, p = welch_psd(y[int(fe.settling_s() * fe.fs_dec):], fe.fs_dec, seconds=32)
        ax.semilogy(f[1:], p[1:], color=SOURCE_COLOURS[key], label=SOURCE_LABELS[key] + " (after chain)")
    mark_freqs(ax, fe.f1_hz)
    ax.set_xlim(0, fe.fs_dec / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (m²/Hz)")
    ax.set_ylim(top=1e2)
    ax.set_title("(a) After filtering, shake error shares the gallop band")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.5, ncol=2)

    ax = fig.add_subplot(grid[0, 1])
    names = list(cfg.SCENARIOS)
    keys = ("shake", "geometry", "noise")
    width = 0.2
    y0 = np.arange(len(names))
    for i, key in enumerate(keys):
        vals = [budgets[n]["peak"]["fir"][f"{key}_error_rms_m"] for n in names]
        ax.barh(y0 + (i - 1) * width, vals, height=width * 0.9, color=SOURCE_COLOURS[key], label=SOURCE_LABELS[key])
    sig = [budgets[n]["peak"]["fir"]["signal_rms_m"] for n in names]
    ax.plot(sig, y0, "D", color=BLUE, ms=7, mec="white", label="Gallop signal RMS")
    ax.set_yticks(y0, names)
    ax.set_xlim(0, max(sig) * 1.15)
    ax.invert_yaxis()
    ax.set_xlabel("RMS after the chain (m), peak-gallop window, FIR path")
    ax.set_title("(b) Error budget per scenario")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=7.5, ncol=2)

    ax = fig.add_subplot(grid[1, :])
    truth = fe.run(m.true_dz_m, m.time_s)
    shake = fe.run(m.error_shake_m, m.time_s)
    win = int(10 * fe.fs_dec)
    kernel = np.ones(win) / win
    roll = lambda y: np.sqrt(np.convolve(y ** 2, kernel, mode="same"))  # noqa: E731
    sel = truth.t_fir > fe.settling_s() - fe.hp_fir.delay_s
    ax.plot(truth.t_fir[sel], roll(truth.y_fir)[sel], color=BLUE, label="Gallop (filtered truth), 10 s RMS")
    ax.plot(shake.t_fir[sel], roll(shake.y_fir)[sel], color=VIOLET, label="Camera-shake error after chain, 10 s RMS")
    ax.axhline(0.75 / math.sqrt(2), color=INK2, lw=0.9, ls="--")
    ax.text(21, 0.75 / math.sqrt(2) + 0.02, "RMS of a sinusoid at the 0.75 m alert amplitude", fontsize=8.5, color=INK2)
    ax.set_xlim(20, 118)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS (m)")
    ax.set_title(f"(c) {cfg.DESIGN_SCENARIO}: shake error grows with wind, the same driver as gallop")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Fig. 10  Camera shake is the limiting error: it overlaps the gallop band, so filtering in time cannot remove it",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig10_shake_limit.png", dpi)


# =============================================================================
# Summary
# =============================================================================
def shake_band_fraction(fe, timescale_s, fs):
    """Return the fraction of shake RMS the chain passes, for the simulator's first-order (AR(1)) shake model.

    Shake follows s[n] = a s[n-1] + w[n] with a = exp(-1 / (tau fs)), whose PSD is (1 - a^2) / |1 - a e^-jw|^2.
    The fraction is sqrt(integral |H_aa H_hp|^2 S df / integral S df) over the band the chain keeps.
    """
    a = math.exp(-1.0 / (timescale_s * fs))
    f = np.linspace(0.0, fs / 2.0, 30001)
    psd = (1 - a * a) / np.abs(1 - a * np.exp(-2j * np.pi * f / fs)) ** 2
    keep = f < fe.fs_dec / 2.0
    h = filters.fir_response(fe.antialias.taps, fs, f[keep]) * filters.fir_response(fe.hp_fir.taps, fe.fs_dec, f[keep])
    trapezoid = lambda y, x: float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)  # noqa: E731
    return math.sqrt(trapezoid(np.abs(h) ** 2 * psd[keep], f[keep]) / trapezoid(psd, f))


def write_summary(fe, run, measurements, budgets, figure_paths, out):
    """Write design_summary.md and design_summary.json with every design number and result."""
    aa, fir, iir = fe.antialias, fe.hp_fir, fe.hp_iir
    m = measurements[cfg.DESIGN_SCENARIO]
    shake_raw = rms(m.error_shake_m[int(FULL_WINDOW_S[0] * m.fs):])
    shake_out = budgets[cfg.DESIGN_SCENARIO]["full"]["fir"]["shake_error_rms_m"]
    tau = float(run.meta["config"]["SHAKE_TIMESCALE_S"])
    data = {
        "conductor": cfg.CONDUCTOR, "station": m.station, "f1_hz": fe.f1_hz, "metres_per_px": m.metres_per_px,
        "antialias": {"numtaps": aa.numtaps, "formula_numtaps": aa.formula_numtaps, "beta": aa.beta,
                      "cutoff_hz": aa.cutoff_hz, "delay_s": aa.delay_s, "measured_atten_db": aa.measured_atten_db,
                      "measured_ripple_db": aa.measured_ripple_db},
        "highpass_fir": {"numtaps": fir.numtaps, "formula_numtaps": fir.formula_numtaps, "beta": fir.beta,
                         "design_atten_db": fir.design_atten_db, "cutoff_hz": fir.cutoff_hz, "delay_s": fir.delay_s,
                         "measured_atten_db": fir.measured_atten_db, "measured_ripple_db": fir.measured_ripple_db},
        "highpass_iir": {"order": iir.order, "cutoff_hz": iir.cutoff_hz, "analog_cutoff_rad_s": iir.analog_cutoff_rad_s,
                         "group_delay_s_at_f1_f2_f3": [fe.iir_delay_s(k * fe.f1_hz) for k in (1, 2, 3)],
                         "max_pole_radius": float(np.abs(iir.digital_zpk[1]).max())},
        "shake": {"raw_rms_m": shake_raw, "after_chain_rms_m": shake_out, "theory_fraction_passed": shake_band_fraction(fe, tau, fe.fs)},
        "budgets": budgets, "figures": [p.name for p in figure_paths]}
    (out / "design_summary.json").write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")

    def row(name, window, path):
        b = budgets[name][window][path]
        return (f"| {name} | {path.upper()} | {b['signal_rms_m']:.3f} | {b['shake_error_rms_m']:.3f} | "
                f"{b['geometry_error_rms_m']:.3f} | {b['noise_error_rms_m']:.3f} | {b['total_error_rms_m']:.3f} | "
                f"{b['snr_db']:.1f} |")

    gd = data["highpass_iir"]["group_delay_s_at_f1_f2_f3"]
    lines = [
        "# Filter design summary",
        "",
        f"Generated by `tools/design_filters.py` from `dsp_config.py` and `{cfg.RUNS_DIR}/`. Signal: {cfg.CONDUCTOR} "
        f"at {int(m.station[1:])} % of span; one-loop frequency f1 = {fe.f1_hz:.4f} Hz (from metadata.json); "
        f"1 px = {m.metres_per_px:.3f} m at that point. Camera shake is not removed.",
        "",
        "## Specifications and where they come from",
        "",
        "| Item | Value | Reason |",
        "|---|---|---|",
        f"| Input rate | {fe.fs:.0f} Hz | Video frame rate |",
        f"| Decimation | ÷{fe.factor} → {fe.fs_dec} Hz | Gallop is 0.08–3 Hz [OB Table 1.3-1]; 7.5 Hz is enough and 4x cheaper |",
        f"| Anti-alias passband | 0–{aa.pass_hz} Hz | Top of the galloping band |",
        f"| Anti-alias stopband | ≥ {aa.stop_hz} Hz, ≥ {aa.atten_db:.0f} dB | 7.5 − 3.0 Hz: only content above this folds onto 0–3 Hz (Fig. 4) |",
        f"| High-pass stopband | ≤ {fir.stop_hz:.4f} Hz (0.2 f1), ≥ {fir.atten_db:.0f} dB | Blowout follows the mean wind (tens of seconds) |",
        f"| High-pass passband | ≥ {fir.pass_hz:.4f} Hz (0.6 f1), ≤ {iir.ripple_db} dB | f1 sits well inside the passband |",
        "",
        "## Designs",
        "",
        "| Filter | Method | Size | Key numbers | Delay | Measured |",
        "|---|---|---|---|---|---|",
        f"| Anti-alias | Kaiser window, low-pass | N = {aa.numtaps} (formula {aa.formula_numtaps}) | β = {aa.beta:.3f}, cutoff {aa.cutoff_hz} Hz | {aa.delay_samples:.0f} samples = {aa.delay_s:.3f} s | {aa.measured_atten_db:.1f} dB stop, ±{aa.measured_ripple_db * 1000:.1f} mdB pass |",
        f"| High-pass FIR | Kaiser window, high-pass | N = {fir.numtaps} (formula {fir.formula_numtaps}) | β = {fir.beta:.3f} (designed for {fir.design_atten_db:.0f} dB), cutoff {fir.cutoff_hz:.4f} Hz | {fir.delay_samples:.0f} samples = {fir.delay_s:.2f} s, all frequencies | {fir.measured_atten_db:.1f} dB stop, {fir.measured_ripple_db:.3f} dB pass |",
        f"| High-pass IIR | Butterworth, bilinear transform, {len(iir.sos)} biquads | order {iir.order} | Ωc = {iir.analog_cutoff_rad_s:.4f} rad/s pre-warped, fc = {iir.cutoff_hz:.4f} Hz, max pole radius {data['highpass_iir']['max_pole_radius']:.4f} | {gd[0]:.2f} / {gd[1]:.2f} / {gd[2]:.2f} s at f1 / f2 / f3 | meets {iir.atten_db:.0f} dB and {iir.ripple_db} dB (tests) |",
        "",
        "Kaiser's formulas are estimates. Each FIR design is measured on a dense grid and, if it misses the spec, "
        "redesigned for 1 dB more attenuation until it passes. The anti-alias filter passed first time; the high-pass "
        f"needed {fir.design_atten_db - fir.atten_db:.0f} dB of margin ({fir.formula_numtaps} → {fir.numtaps} taps).",
        "",
        "## Error budget after the chain (RMS, metres)",
        "",
        f"Reference = the same chain applied to the true displacement. Peak-gallop window {GALLOP_WINDOW_S[0]:.0f}–{GALLOP_WINDOW_S[1]:.0f} s.",
        "",
        "| Run | Path | Gallop signal | Shake | Blowout/geometry | Noise | Total error | SNR (dB) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in cfg.SCENARIOS:
        lines += [row(name, "peak", "fir"), row(name, "peak", "iir")]
    lines += [
        "",
        "## Findings",
        "",
        f"- **Blowout is solved.** Without filtering, the blowout and geometry error is {rms(m.error_geometry_m[int(FULL_WINDOW_S[0] * m.fs):]):.3f} m RMS in "
        f"{cfg.DESIGN_SCENARIO}; after either high-pass it is {budgets[cfg.DESIGN_SCENARIO]['full']['fir']['geometry_error_rms_m']:.3f} m (Figs. 6, 9).",
        f"- **Camera shake is not.** Shake error is {shake_raw:.3f} m RMS before filtering and {shake_out:.3f} m after "
        f"({100 * shake_out / shake_raw:.0f} % remains). The shake model is a first-order random process with a "
        f"{1 / (2 * math.pi * tau):.2f} Hz corner; passing its spectrum through the chain's responses predicts "
        f"{100 * shake_band_fraction(fe, tau, fe.fs):.0f} % of its RMS survives for a steady process, so the measured "
        "share is, if anything, higher than theory. Its energy sits in the gallop band (Figs. 2, 10), so any filter that "
        "keeps the gallop keeps the shake.",
        "- **Shake grows with wind, like gallop.** The error is largest exactly when an alert matters (Fig. 10c). "
        "A temporal-filtering-only camera monitor is therefore limited by mount stability; stabilization "
        "(fixed reference features) or spatial filtering would be needed, which is future work.",
        f"- **Latency trade-off.** The FIR keeps the waveform shape but delays it {fir.delay_s:.1f} s (+{aa.delay_s:.2f} s anti-alias); "
        f"the IIR delays the gallop modes only {gd[1]:.2f}–{gd[0]:.2f} s but with phase distortion and ringing after steps (Fig. 7).",
        "",
        "## Figure guide",
        "",
        "| Figure | Shows | Use it to explain |",
        "|---|---|---|",
        "| fig01_input_signal | Measured x[n] vs truth, and each error part vs time | What the filters must remove |",
        "| fig02_input_spectrum | PSD of gallop, blowout, shake, noise with every spec edge | Why each band edge sits where it does |",
        "| fig03_antialias_design | h[n], Kaiser window, magnitude vs spec, passband ripple | Window method and the Kaiser β/N formulas |",
        "| fig04_aliasing_map | Folding at k·3.75 Hz, worst alias per output frequency | Why the stop edge is 4.5 Hz, not 3.75 Hz |",
        "| fig05_decimation_check | Kept samples and spectra before/after | Decimation keeps the gallop band intact |",
        "| fig06_highpass_magnitude | FIR and IIR vs the same spec mask | Both designs meet spec; how differently they get there |",
        "| fig07_delay_and_step | Group delay and step response | Linear vs nonlinear phase, latency for alerts |",
        "| fig08_pole_zero | s-plane poles → bilinear → z-plane | Pre-warping, bilinear transform, stability |",
        "| fig09_filter_outputs | Chain output vs filtered truth, S1 and S2 | The filters work; shake is what is left |",
        "| fig10_shake_limit | Post-chain PSD, error budget, RMS vs time | Camera shake as the proven limit of this approach |",
        ""]
    (out / "design_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out / "design_summary.md"


def main(argv=None):
    """Design the filters, run every scenario, draw the figures, and write the summary."""
    parser = argparse.ArgumentParser(description="Design the gallop DSP front-end filters and plot the evidence.")
    parser.add_argument("--runs-dir", default=str(PROJECT / cfg.RUNS_DIR))
    parser.add_argument("--out", default=str(PROJECT / cfg.FIGURE_DIR))
    args = parser.parse_args(argv)
    runs_dir, out = Path(args.runs_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = setup_matplotlib()

    runs, measurements = {}, {}
    for name in cfg.SCENARIOS:
        runs[name] = load_run(runs_dir / name)
        measurements[name] = measure(runs[name], cfg.CONDUCTOR, cfg.STATION_FRACTION, cfg.LOCALIZATION_NOISE_PX,
                                     cfg.NOISE_SEED, cfg.REFERENCE_WINDOW_S)
    run = runs[cfg.DESIGN_SCENARIO]
    _RUN_FOR_CFG["run"] = run
    fe = FrontEnd(run.fs, run.f1_hz(cfg.CONDUCTOR), cfg)
    budgets = {name: {"peak": error_budget(fe, measurements[name], GALLOP_WINDOW_S),
                      "full": error_budget(fe, measurements[name], FULL_WINDOW_S)} for name in cfg.SCENARIOS}

    m = measurements[cfg.DESIGN_SCENARIO]
    dpi = cfg.FIGURE_DPI
    paths = [fig_input_signal(plt, run, m, out, dpi), fig_input_spectrum(plt, m, fe, out, dpi),
             fig_antialias(plt, fe, out, dpi), fig_aliasing(plt, fe, out, dpi), fig_decimation(plt, m, fe, out, dpi),
             fig_highpass_magnitude(plt, fe, out, dpi), fig_delay_and_step(plt, fe, out, dpi),
             fig_pole_zero(plt, fe, out, dpi), fig_filter_outputs(plt, fe, measurements, out, dpi),
             fig_shake_limit(plt, fe, measurements, budgets, out, dpi)]
    summary = write_summary(fe, run, measurements, budgets, paths, out)
    for path in paths + [summary]:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
