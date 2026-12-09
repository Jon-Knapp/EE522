"""
make_slide_figures.py - Draws the figures for the presentation deck at slide size.

Each figure is drawn at the size it is shown on a 13.33 x 7.5 in slide, with
14-16 pt sans-serif text, so it reads from the back of a classroom. Everything
comes from the same gallop_dsp code, dsp_config.py settings, and test_runs/ as
the report figures. PNGs are written to project_presentation/figures/.

Usage (from the Project folder):
    python tools/make_slide_figures.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import dsp_config as cfg  # noqa: E402
from gallop_dsp import alerts, filters, scoring, spectral  # noqa: E402
from gallop_dsp.chain import FrontEnd  # noqa: E402
from gallop_dsp.io import load_run  # noqa: E402
from gallop_dsp.measurement import measure  # noqa: E402

BLUE, ORANGE, VIOLET, AMBER, GREY, INK, INK2, MASK, YELLOW, GREEN = (
    "#257de0", "#f47230", "#6a4ce2", "#c98500", "#8c8c8c", "#14213d", "#5b6475", "#dde3ea", "#f2c14e", "#1a9e6a")
DPI = 220


def setup():
    """Large sans-serif defaults that match the deck's Calibri body text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Carlito", "Calibri", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
        "legend.fontsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": "#e8ecf1", "grid.linewidth": 0.8, "axes.linewidth": 0.9,
        "axes.edgecolor": "#9aa3b2", "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    return plt


def save(plt, fig, out, name):
    """Save a figure as PNG at slide resolution and close it."""
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)


def load_measurement(runs_dir, scenario, name):
    """Load a run and measure one conductor at the configured tracking point."""
    run = load_run(Path(runs_dir) / scenario)
    index = [c["name"] for c in run.meta["config"]["CONDUCTORS"]].index(name)
    m = measure(run, name, cfg.STATION_FRACTION, cfg.LOCALIZATION_NOISE_PX, cfg.NOISE_SEED + index,
                cfg.REFERENCE_WINDOW_S)
    return run, m, FrontEnd(run.fs, run.f1_hz(name), cfg)


def camera_frame(plt, runs_dir, out):
    """Annotated simulated camera frame (left half of the span)."""
    import matplotlib.image as mpimg
    run = load_run(Path(runs_dir) / "S1_clean")
    frame = 2700
    img = mpimg.imread(str(Path(runs_dir) / "S1_clean" / "frames" / f"frame_{frame:05d}.png"))
    top, bottom, right = 290, 486, 720
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    ax.imshow(img[top:bottom, :right], extent=(0, right, bottom, top))
    ax.set_xlim(0, 990)
    ax.set_ylim(bottom, top)
    ax.axis("off")
    c = run.columns
    x_edge = right - 10
    for text, wires in (("shield wires (2)", ("shield", "shield_2")), ("phase A", ("phase_A",)),
                        ("phase B", ("phase_B",)), ("phase C", ("phase_C",))):
        vs = []
        for w in wires:
            u1, v1 = c[f"{w}_x025_u_px"][frame], c[f"{w}_x025_v_px"][frame]
            u2, v2 = c[f"{w}_x050_u_px"][frame], c[f"{w}_x050_v_px"][frame]
            vs.append(v1 + (v2 - v1) * (x_edge - u1) / (u2 - u1))
        y = float(np.mean(vs))
        ax.annotate(text, xy=(x_edge, y), xytext=(right + 28, y), va="center", fontsize=14, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    u, v = c["phase_A_x025_u_px"][frame], c["phase_A_x025_v_px"][frame]
    ax.plot(u, v, "o", ms=13, mfc="none", mec=ORANGE, mew=2.5)
    ax.annotate("tracked point", xy=(u + 4, v + 8), xytext=(u + 60, bottom - 16), ha="left", va="center",
                fontsize=14, color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1.4})
    ax.text(40, bottom - 16, "tower", fontsize=13, color=INK, ha="center", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
    save(plt, fig, out, "camera_frame.png")


def loops(plt, out):
    """The 1-, 2-, and 3-loop standing-wave shapes, with the tracked point marked."""
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    x = np.linspace(0, 1, 300)
    for k, colour in zip((1, 2, 3), (GREY, BLUE, VIOLET)):
        offset = (3 - k) * 2.5
        ax.plot(x, np.sin(k * np.pi * x) + offset, color=colour, lw=2.6)
        ax.plot(x, -np.sin(k * np.pi * x) + offset, color=colour, lw=1.3, ls="--")
        ax.plot(0.25, np.sin(k * np.pi * 0.25) + offset, "o", color=ORANGE, ms=9)
        ax.text(1.04, offset, f"{k} loop{'s' if k > 1 else ''}\n~{0.25 * k:.2f} Hz", fontsize=14, va="center",
                color=colour)
    ax.axvline(0.25, color=ORANGE, lw=1.0, ls=":")
    ax.set_xlim(0, 1.32)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["tower", "25 %", "50 %", "75 %", "tower"])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    save(plt, fig, out, "loops.png")


def psd(plt, runs_dir, out):
    """Where each part of the measured signal lives in frequency."""
    run, m, fe = load_measurement(runs_dir, cfg.DESIGN_SCENARIO, cfg.CONDUCTOR)
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    parts = ((m.true_dz_m, BLUE, "gallop", 2 * fe.f1_hz, (0.58, 6.0)),
             (m.error_geometry_m - m.error_geometry_m.mean(), AMBER, "slow sway", 0.03, (0.0105, 1.5e-7)),
             (m.error_shake_m, VIOLET, "camera shake", 1.5, (1.35, 0.6)),
             (m.error_noise_m, GREY, "pixel noise", 8.0, (4.6, 2e-7)))
    for x, colour, label, f_point, xytext in parts:
        f, p = spectral.welch_psd(x, m.fs, segment_s=64.0, overlap=0.5)
        ax.loglog(f[1:], p[1:], color=colour, lw=1.8)
        k = np.argmin(np.abs(f - f_point))
        ax.annotate(label, xy=(f[k], p[max(k - 1, 1):k + 2].max()), xytext=xytext, color=colour, fontsize=15,
                    fontweight="bold", ha="left", va="center", arrowprops={"arrowstyle": "-", "color": colour, "lw": 1.2})
    hp, aa = fe.hp_fir, fe.antialias
    ax.axvspan(0.01, hp.pass_hz, color=MASK, alpha=0.8, lw=0)
    ax.axvspan(aa.pass_hz, m.fs / 2, color=MASK, alpha=0.8, lw=0)
    for k in (1, 2, 3):
        ax.axvline(k * fe.f1_hz, color=INK2, lw=0.9, ls=":")
    for x, text in ((0.035, "REMOVED"), (0.68, "KEPT: gallop band"), (6.6, "REMOVED")):
        ax.text(x, 0.975, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=14,
                color=INK, fontweight="bold")
    ax.set_xlim(0.01, m.fs / 2)
    ax.set_ylim(1e-9, 1e2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (m$^2$/Hz)")
    save(plt, fig, out, "psd.png")
    return fe


def lowpass(plt, fe, out):
    """Anti-alias low-pass magnitude with the regions that matter for decimation."""
    aa = fe.antialias
    f = np.linspace(0, aa.fs / 2, 3001)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvspan(0, aa.pass_hz, color=BLUE, alpha=0.08, lw=0)
    ax.fill_between([aa.stop_hz, aa.fs / 2], -aa.atten_db, 8, color=MASK, alpha=0.9, lw=0)
    ax.plot(f, filters.db(filters.fir_response(aa.taps, aa.fs, f)), color=BLUE)
    ax.axvline(fe.fs_dec / 2, color=INK, lw=1.2, ls="--")
    ax.text(1.5, -112, "keep\n0–3 Hz", ha="center", fontsize=14, color=BLUE, fontweight="bold")
    ax.text(fe.fs_dec / 2 - 0.15, -45, "new Nyquist\n3.75 Hz", ha="right", fontsize=13, color=INK)
    ax.text(10.2, -30, "must be 60 dB down\n(1000× smaller)\nabove 4.5 Hz", ha="center", fontsize=14,
            color=INK)
    ax.set_xlim(0, aa.fs / 2)
    ax.set_ylim(-120, 8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    save(plt, fig, out, "lowpass.png")


def sway_magnitude(plt, fe, out):
    """Both sway filters against the same specification."""
    fir, iir = fe.hp_fir, fe.hp_iir
    fs = fe.fs_dec
    f = np.logspace(np.log10(0.005), np.log10(fs / 2), 2000)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.fill_between([f[0], fir.stop_hz], -fir.atten_db, 8, color=MASK, alpha=0.9, lw=0)
    ax.semilogx(f, filters.db(filters.fir_response(fir.taps, fs, f)), color=BLUE, label=f"FIR, {fir.numtaps} taps")
    ax.semilogx(f, filters.db(filters.sos_response(iir.sos, fs, f)), color=ORANGE, label=f"IIR, order {iir.order}")
    for k in (1, 2, 3):
        ax.axvline(k * fe.f1_hz, color=INK2, lw=0.9, ls=":")
    ax.text(0.012, -30, "block sway\n(below 0.05 Hz)", ha="center", fontsize=14, color=INK)
    ax.text(0.9, -30, "pass gallop\n(above 0.15 Hz)", ha="center", fontsize=14, color=INK)
    ax.set_ylim(-100, 8)
    ax.set_xlim(f[0], fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.legend(loc="lower right")
    save(plt, fig, out, "sway_magnitude.png")


def delay(plt, fe, out):
    """Group delay and step response of the two sway filters."""
    fir, iir = fe.hp_fir, fe.hp_iir
    fs = fe.fs_dec
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))
    ax = axes[0]
    f = np.logspace(np.log10(0.1), np.log10(fs / 2 * 0.98), 600)
    ax.semilogx(f, np.full_like(f, fir.delay_s), color=BLUE, label="FIR")
    ax.semilogx(f, filters.sos_group_delay_s(iir.sos, fs, f), color=ORANGE, label="IIR")
    for k in (1, 2, 3):
        ax.axvline(k * fe.f1_hz, color=INK2, lw=0.9, ls=":")
    ax.set_ylim(0, 15)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Delay (s)")
    ax.set_title("How long each frequency is held back")
    ax.legend(loc="center right")
    ax = axes[1]
    n = np.arange(int(30 * fs))
    step = np.ones(len(n))
    ax.plot(n / fs, filters.fir_filter(fir.taps, step), color=BLUE, label="FIR")
    ax.plot(n / fs, filters.sos_filter(iir.sos, step), color=ORANGE, label="IIR")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Seconds after a sudden 1 m jump")
    ax.set_ylabel("Output (m)")
    ax.set_title("Response to a sudden jump")
    ax.legend(loc="upper right")
    fig.tight_layout(w_pad=2.5)
    save(plt, fig, out, "delay.png")


def pole_zero(plt, fe, out):
    """Butterworth poles and zeros: whole unit circle and a zoom near z = 1."""
    z, p, _ = fe.hp_iir.digital_zpk
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    for ax, zoom in zip(axes, (False, True)):
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color=INK2, lw=1.2)
        ax.plot(p.real, p.imag, "x", color=ORANGE, ms=12, mew=2.5, label="6 poles")
        ax.plot(z.real, z.imag, "o", color=BLUE, ms=12, mfc="none", mew=2.5, label="6 zeros at z = 1")
        ax.set_aspect("equal")
        ax.set_xlabel("Real")
        if zoom:
            ax.set_xlim(0.8, 1.04)
            ax.set_ylim(-0.13, 0.13)
            ax.set_title("Zoomed in near z = 1")
        else:
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_ylabel("Imaginary")
            ax.set_title("Unit circle")
            ax.legend(loc="lower left", fontsize=13)
            ax.add_patch(__import__("matplotlib").patches.Rectangle((0.8, -0.13), 0.24, 0.26, fill=False,
                                                                     ec=INK, lw=1.0, ls="--"))
    fig.tight_layout(w_pad=2.0)
    save(plt, fig, out, "pole_zero.png")


def stft_example(plt, runs_dir, out):
    """One 16 s analysis window and its spectrum, showing how frequency and size are read."""
    run, m, fe = load_measurement(runs_dir, cfg.DESIGN_SCENARIO, cfg.CONDUCTOR)
    chain = fe.run(m.displacement_m, m.time_s)
    y, t0 = fe.path_output(chain, "fir")
    fs = fe.fs_dec
    n_win = int(round(cfg.STFT_WINDOW_S * fs))
    t_comp = t0 + np.arange(len(y)) / fs - fe.path_delay_s("fir")
    start = int(np.argmin(np.abs(t_comp - 84.0)))
    seg = y[start:start + n_win]
    w = np.hanning(n_win)
    f_hat, a_hat, power = spectral.estimate_peak(seg, fs, w, cfg.STFT_NFFT, cfg.SEARCH_LOW_FRACTION * fe.f1_hz,
                                                 cfg.SEARCH_HIGH_FRACTION * fe.f1_hz)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    tt = np.arange(n_win) / fs
    ax.plot(tt, seg, color=GREY, lw=1.4, label="filtered signal")
    ax.plot(tt, seg * w, color=BLUE, lw=2.0, label="after Hann window")
    ax.plot(tt, w * np.abs(seg).max(), color=INK2, lw=1.0, ls="--")
    ax.set_xlabel("Time within the 16 s window (s)")
    ax.set_ylabel("Height (m)")
    ax.set_title("1. Take the last 16 s and taper the ends")
    ax.legend(loc="lower right", fontsize=12)
    ax = axes[1]
    f = np.arange(len(power)) * fs / cfg.STFT_NFFT
    amp = 2 * np.sqrt(power) / w.sum()
    ax.plot(f, amp, color=BLUE)
    ax.plot(f_hat, a_hat, "o", color=ORANGE, ms=10)
    ax.annotate(f"peak: {f_hat:.3f} Hz, size {a_hat:.2f} m\n→ 2 loops (2 × {fe.f1_hz:.3f} Hz)",
                xy=(f_hat, a_hat), xytext=(f_hat + 0.25, a_hat * 0.82), fontsize=14, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2})
    for k in (1, 2, 3):
        ax.axvline(k * fe.f1_hz, color=INK2, lw=0.9, ls=":")
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, a_hat * 1.25)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Size (m)")
    ax.set_title("2. Find the tallest peak in its spectrum")
    fig.tight_layout(w_pad=2.5)
    save(plt, fig, out, "stft_example.png")
    return f_hat, a_hat


def hysteresis(plt, runs_dir, out):
    """The thermostat-style alarm on the S3 stepped test (true values)."""
    run = load_run(Path(runs_dir) / "S3_kinematic_steps")
    name = cfg.CONDUCTOR
    t, a = run.time_s, run.columns[f"{name}_amplitude_m"]
    eps = scoring.true_episodes(run, name)
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    for ep in eps:
        ax.axvspan(ep["t_raise"], ep["t_clear"], color=YELLOW, alpha=0.35, lw=0)
        ax.text((ep["t_raise"] + ep["t_clear"]) / 2, 2.05, "ALARM ON", ha="center", fontsize=14, color=INK,
                fontweight="bold")
    ax.plot(t, a, color=INK, lw=2.2)
    ax.axhline(cfg.ALERT_THRESHOLD_M, color=ORANGE, lw=2.0, ls="--")
    ax.axhline(cfg.ALERT_CLEAR_M, color=BLUE, lw=2.0, ls="--")
    ax.text(41.5, cfg.ALERT_THRESHOLD_M + 0.06, "turns ON at 0.75 m", color=ORANGE, fontsize=14, fontweight="bold")
    ax.text(41.5, cfg.ALERT_CLEAR_M - 0.2, "turns OFF below 0.5 m", color=BLUE, fontsize=14, fontweight="bold")
    ax.set_ylim(0, 2.3)
    ax.set_xlim(0, 120)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gallop size (m)")
    save(plt, fig, out, "hysteresis.png")


def before_after(plt, runs_dir, out):
    """Measured motion before filtering and the output after, for the realistic test."""
    run, m, fe = load_measurement(runs_dir, cfg.DESIGN_SCENARIO, cfg.CONDUCTOR)
    chain = fe.run(m.displacement_m, m.time_s)
    truth = fe.run(m.true_dz_m, m.time_s)
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.0), sharex=True)
    ax = axes[0]
    ax.plot(m.time_s, m.displacement_m, color=GREY, lw=0.8, label="what the camera measured")
    ax.plot(m.time_s, m.true_dz_m, color=BLUE, lw=1.2, label="true gallop")
    ax.set_title("Before filtering")
    ax.set_ylabel("Height (m)")
    ax.set_ylim(-1.4, 2.6)
    ax.legend(loc="upper left", ncol=2, fontsize=13)
    ax = axes[1]
    ax.plot(chain.t_fir, chain.y_fir, color=BLUE, lw=1.2, label="filter output")
    ax.plot(truth.t_fir, truth.y_fir, color=INK, lw=1.0, label="filtered truth")
    ax.set_title("After filtering")
    ax.set_ylabel("Height (m)")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(-1.6, 2.6)
    ax.set_xlim(0, 120)
    ax.legend(loc="upper left", ncol=2, fontsize=13)
    fig.tight_layout(h_pad=1.0)
    save(plt, fig, out, "before_after.png")


def alarm_runs(plt, runs_dir, out):
    """Estimated vs true size with alarm bars: real gallop (S2) and the ice drop (S4)."""
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True)
    for ax, (scenario, name, title) in zip(axes, (("S2_defaults", cfg.CONDUCTOR, "Real gallop (S2, phase A)"),
                                                  ("S4_ice_shed", "phase_C", "Ice drop, not gallop (S4, phase C)"))):
        run, m, fe = load_measurement(runs_dir, scenario, name)
        chain = fe.run(m.displacement_m, m.time_s)
        eps_true = scoring.true_episodes(run, name, cfg.ICE_SHED_IS_GALLOP)
        ax.plot(run.time_s, run.columns[f"{name}_amplitude_m"], color=INK, lw=1.8, label="true size")
        for ep in eps_true:
            ax.axvspan(ep["t_raise"], ep["t_clear"], color=MASK if ep["kind"] == "gallop" else YELLOW, alpha=0.8, lw=0)
        for i, path in enumerate(("fir", "iir")):
            y, t0 = fe.path_output(chain, path)
            tr = spectral.analyze(y, fe.fs_dec, t0, fe.path_delay_s(path), fe.f1_hz, cfg.STATION_FRACTION,
                                  cfg.STFT_WINDOW_S, cfg.STFT_OVERLAP, cfg.STFT_NFFT,
                                  (cfg.SEARCH_LOW_FRACTION, cfg.SEARCH_HIGH_FRACTION), cfg.MAX_MODE,
                                  fe.path_settled_s(path))
            _, eps = alerts.hysteresis(tr.t_available, tr.amp_modal_m, tr.valid, cfg.ALERT_THRESHOLD_M, cfg.ALERT_CLEAR_M)
            colour = BLUE if path == "fir" else ORANGE
            v = tr.valid
            ax.plot(tr.t_available[v], tr.amp_modal_m[v], "-o", color=colour, ms=4, lw=1.5,
                    label=f"{path.upper()} estimate")
            bars = [(r, (run.time_s[-1] if c is None else c) - r) for r, c in eps]
            ax.broken_barh(bars, (0.88 - 0.09 * i, 0.07), transform=ax.get_xaxis_transform(), color=colour, zorder=3)
        ax.axhline(cfg.ALERT_THRESHOLD_M, color=INK, lw=1.0, ls="--")
        ax.set_ylim(0, max(1.0, np.nanmax(run.columns[f"{name}_amplitude_m"])) * 1.6)
        ax.set_ylabel("Size (m)")
        ax.set_title(title)
    axes[0].legend(loc="upper left", ncol=3, fontsize=12, bbox_to_anchor=(0, 0.99))
    axes[1].set_xlabel("Time (s)  —  bars show when each alarm is on (FIR top, IIR below)")
    axes[1].set_xlim(0, 120)
    fig.tight_layout(h_pad=1.0)
    save(plt, fig, out, "alarm_runs.png")


def line_of_sight(plt, out):
    """Side view (looking along the span) of how one pixel becomes a height: a line of sight meets the wire's plane."""
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    cam = (0.0, 8.0)                     # camera 210 m from the wire's plane, 8 m up
    plane_x, wire_z = 210.0, 21.0
    slope = (wire_z - cam[1]) / plane_x
    ray = lambda x: cam[1] + slope * x
    ax.axvspan(plane_x - 3, plane_x + 3, color=BLUE, alpha=0.12, lw=0)
    ax.plot([plane_x, plane_x], [0, 36], color=BLUE, lw=1.2, ls=(0, (4, 3)))
    ax.plot([0, plane_x], [cam[1], wire_z], color=ORANGE, lw=2.6)
    ax.plot([plane_x, 300], [wire_z, ray(300)], color=ORANGE, lw=2.0, ls=(0, (4, 3)))
    xs = [55, 110, 160, 265]
    ax.plot(xs, [ray(x) for x in xs], "o", ms=10, mfc="white", mec=GREY, mew=2.0, zorder=4)
    ax.plot([plane_x], [wire_z], "o", ms=14, color=BLUE, zorder=5)
    ax.plot([cam[0]], [cam[1]], "s", ms=15, color=VIOLET, zorder=5)
    ax.plot([-8, 340], [0, 0], color=INK2, lw=1.2)
    ax.annotate("camera: position, aim and lens\nknown from calibration", xy=(cam[0], cam[1] + 0.8), xytext=(-4, 17.5),
                fontsize=14, color=VIOLET, fontweight="bold", va="bottom",
                arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.3))
    ax.text(155, 13.8, "one pixel's line of sight", fontsize=14, color=ORANGE, ha="center", va="top", fontweight="bold")
    ax.text(40, 1.2, "every point on this line lands on\nthe same pixel, so one pixel can't\ntell how far away the wire is",
            fontsize=13.5, color=INK2, va="bottom")
    ax.annotate("", xy=(55, ray(55) - 0.9), xytext=(55, 8.4), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.3))
    ax.text(plane_x + 7, 35.0, "the wire's vertical plane\n(it hangs between\nits two towers)", fontsize=14,
            color=BLUE, ha="left", va="top", fontweight="bold")
    ax.annotate("where they cross\n= the wire\n\u2192 its height in meters", xy=(plane_x + 0.8, wire_z - 0.9),
                xytext=(plane_x + 9, 12.5), fontsize=14, color=INK, ha="left", va="top", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    ax.set_xlim(-8, 340)
    ax.set_ylim(0, 36)
    ax.set_xlabel("Distance from the camera (m)")
    ax.set_ylabel("Height (m)")
    ax.grid(False)
    save(plt, fig, out, "line_of_sight.png")


def main(argv=None):
    """Draw every slide figure."""
    parser = argparse.ArgumentParser(description="Draw the presentation figures.")
    parser.add_argument("--runs-dir", default=str(PROJECT / cfg.RUNS_DIR))
    parser.add_argument("--out", default=str(PROJECT / "project_presentation" / "figures"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    camera_frame(plt, args.runs_dir, out)
    loops(plt, out)
    fe = psd(plt, args.runs_dir, out)
    lowpass(plt, fe, out)
    sway_magnitude(plt, fe, out)
    delay(plt, fe, out)
    pole_zero(plt, fe, out)
    f_hat, a_hat = stft_example(plt, args.runs_dir, out)
    hysteresis(plt, args.runs_dir, out)
    before_after(plt, args.runs_dir, out)
    alarm_runs(plt, args.runs_dir, out)
    line_of_sight(plt, out)
    print(f"STFT example peak: {f_hat:.4f} Hz, {a_hat:.3f} m")
    for path in sorted(out.glob("*.png")):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
