"""
make_report_figures.py - Draws the figures for the IEEE-format project report at column width.

Produces vector PDFs sized for a two-column IEEE conference page (3.5 in single
column, 7.16 in full width) in project_report/figures/:

    fig_input_psd.pdf        PSD of each part of the measured signal, with every filter edge
    fig_filters.pdf          full width: anti-alias magnitude, high-pass magnitude, phase, group delay,
                             impulse responses, Butterworth pole-zero diagram
    fig_time_io.pdf          input and output of the chain in the time domain (S2, phase_A)
    fig_alerts.pdf           amplitude estimates and alerts on the wall clock (S2 phase_A, S4 phase_C)

Every number comes from the same gallop_dsp code and dsp_config.py settings as
tools/design_filters.py and tools/evaluate_pipeline.py.

Usage (from the Project folder):
    python tools/make_report_figures.py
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

BLUE, ORANGE, VIOLET, GREY, INK, INK2, MASK, YELLOW = (
    "#257de0", "#f47230", "#6a4ce2", "#8c8c8c", "#191919", "#666666", "#d9d9d9", "#f2a600")
COL_W, FULL_W = 3.5, 7.16


def setup():
    """Configure matplotlib for small serif figures that match IEEE body text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.linewidth": 0.6,
        "axes.edgecolor": "#9e9e9e", "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42})
    return plt


def fig_input_psd(plt, m, fe, out):
    """PSD of gallop, blowout/geometry, shake, and noise parts of the input, labelled directly, with filter bands."""
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    parts = ((m.true_dz_m, BLUE, "gallop (wanted)", (2 * fe.f1_hz, None), (0.62, 3.0)),
             (m.error_geometry_m - m.error_geometry_m.mean(), ORANGE, "slow sway\n(blowout)", (0.03, None), (0.0115, 2e-7)),
             (m.error_shake_m, VIOLET, "camera shake", (1.5, None), (1.6, 0.3)),
             (m.error_noise_m, GREY, "pixel noise", (8.0, None), (5.2, 2e-7)))
    for x, colour, label, (f_point, _), xytext in parts:
        f, p = spectral.welch_psd(x, m.fs, segment_s=64.0, overlap=0.5)
        ax.loglog(f[1:], p[1:], color=colour, lw=0.9)
        k = np.argmin(np.abs(f - f_point))
        y_point = p[max(k - 1, 1):k + 2].max()
        ax.annotate(label, xy=(f[k], y_point), xytext=xytext, color=colour, fontsize=6.3, ha="left", va="center",
                    arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.6})
    hp, aa = fe.hp_fir, fe.antialias
    ax.axvspan(0.01, hp.stop_hz, color=ORANGE, alpha=0.08, lw=0)
    ax.axvspan(hp.stop_hz, hp.pass_hz, color=MASK, alpha=0.5, lw=0)
    ax.axvspan(aa.pass_hz, m.fs / 2, color=MASK, alpha=0.5, lw=0)
    for x in (hp.stop_hz, hp.pass_hz, aa.pass_hz, aa.stop_hz):
        ax.axvline(x, color=INK, lw=0.6)
    for k in (1, 2, 3):
        ax.axvline(k * fe.f1_hz, color=INK2, lw=0.5, ls=":")
    for x, text in ((0.022, "removed:\nsway"), (0.6, "kept: gallop band"), (6.7, "removed:\ntoo fast")):
        ax.text(x, 0.985, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.3, color=INK)
    ax.set_xlim(0.01, m.fs / 2)
    ax.set_ylim(1e-9, 1e2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power density (m$^2$/Hz)")
    fig.savefig(out / "fig_input_psd.pdf")
    plt.close(fig)


def fig_filters(plt, fe, out):
    """Full-width filter characterization: magnitude, phase, group delay, impulse response, pole-zero."""
    aa, fir, iir = fe.antialias, fe.hp_fir, fe.hp_iir
    fs = fe.fs_dec
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.15))
    ax = axes[0, 0]
    f = np.linspace(0, aa.fs / 2, 3001)
    ax.fill_between([aa.stop_hz, aa.fs / 2], -aa.atten_db, 5, color=MASK, alpha=0.7, lw=0)
    ax.plot(f, filters.db(filters.fir_response(aa.taps, aa.fs, f)), color=BLUE)
    ax.axvline(fe.fs_dec / 2, color=INK, lw=0.6, ls="--")
    ax.text(fe.fs_dec / 2 + 0.2, -15, "new Nyquist\n3.75 Hz", fontsize=6)
    ax.set_ylim(-110, 5)
    ax.set_xlim(0, aa.fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("$|H|$ (dB)")
    ax.set_title(f"(a) Low-pass (anti-alias) FIR, N = {aa.numtaps}")

    fl = np.logspace(np.log10(0.004), np.log10(fs / 2), 2000)
    ax = axes[0, 1]
    ax.fill_between([fl[0], fir.stop_hz], -fir.atten_db, 5, color=MASK, alpha=0.7, lw=0)
    ax.fill_between([fir.pass_hz, fs / 2], -110, -cfg.HP_PASS_RIPPLE_DB, color=MASK, alpha=0.35, lw=0)
    ax.semilogx(fl, filters.db(filters.fir_response(fir.taps, fs, fl)), color=BLUE, label=f"Kaiser FIR, N = {fir.numtaps}")
    ax.semilogx(fl, filters.db(filters.sos_response(iir.sos, fs, fl)), color=ORANGE, label=f"Butterworth IIR, order {iir.order}")
    for k in (1, 2, 3):
        ax.axvline(k * fe.f1_hz, color=INK2, lw=0.5, ls=":")
    ax.set_ylim(-100, 5)
    ax.set_xlim(fl[0], fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("$|H|$ (dB)")
    ax.set_title("(b) Sway filters: magnitude vs. specification")
    ax.legend(loc="lower right")

    cell = axes[0, 2].get_subplotspec().subgridspec(2, 1, hspace=0.15)
    axes[0, 2].remove()
    ax_f = fig.add_subplot(cell[0])
    ax_i = fig.add_subplot(cell[1], sharex=ax_f)
    fp = np.linspace(0.02, 2.0, 1500)
    ph_fir = np.unwrap(np.angle(filters.fir_response(fir.taps, fs, fp)))
    ph_iir = np.unwrap(np.angle(filters.sos_response(iir.sos, fs, fp)))
    ph_iir -= 2 * np.pi * np.round(ph_iir[-1] / (2 * np.pi))     # remove the arbitrary 2*pi offset of unwrapping
    ax_f.plot(fp, ph_fir, color=BLUE)
    ax_i.plot(fp, ph_iir, color=ORANGE)
    for a in (ax_f, ax_i):
        for k in (1, 2, 3):
            a.axvline(k * fe.f1_hz, color=INK2, lw=0.5, ls=":")
    ax_f.text(0.97, 0.88, f"FIR: linear, slope $-2\\pi\\cdot${fir.delay_s:.2f} s", transform=ax_f.transAxes,
              ha="right", va="top", fontsize=6, color=BLUE)
    ax_i.text(0.97, 0.88, "IIR: nonlinear", transform=ax_i.transAxes, ha="right", va="top", fontsize=6,
              color=ORANGE)
    ax_f.tick_params(labelbottom=False)
    ax_f.set_title("(c) Sway filters: phase (rad)")
    ax_i.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("FIR")
    ax_i.set_ylabel("IIR")
    ax_i.set_xlim(0, 2.0)

    ax = axes[1, 0]
    fg = np.logspace(np.log10(0.1), np.log10(fs / 2 * 0.98), 600)
    ax.semilogx(fg, np.full_like(fg, fir.delay_s), color=BLUE, label=f"FIR: {fir.delay_s:.2f} s at all $f$")
    ax.semilogx(fg, filters.sos_group_delay_s(iir.sos, fs, fg), color=ORANGE, label="IIR")
    gd = [fe.iir_delay_s(k * fe.f1_hz) for k in (1, 2, 3)]
    ax.plot([k * fe.f1_hz for k in (1, 2, 3)], gd, "o", color=ORANGE, ms=3)
    ax.text(0.5, 4.0, "IIR at $f_1, f_2, f_3$: " + ", ".join(f"{d:.2f}" for d in gd) + " s", fontsize=6,
            color=ORANGE)
    ax.set_ylim(0, 19)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Group delay (s)")
    ax.set_title("(d) Sway filters: group delay")
    ax.legend(loc="upper right", ncol=2)

    ax = axes[1, 1]
    n = np.arange(fir.numtaps)
    ax.vlines(n / fs, 0, fir.taps, color=BLUE, lw=0.6)
    ax.plot(n / fs, fir.taps, ".", color=BLUE, ms=1.5, label="FIR $h[n]$")
    imp = np.zeros(fir.numtaps)
    imp[0] = 1.0
    ax.plot(n / fs, filters.sos_filter(iir.sos, imp), color=ORANGE, lw=0.9, label="IIR $h[n]$")
    ax.set_xlabel("Time (s), $n/f_s$ at 7.5 Hz")
    ax.set_ylabel("$h[n]$")
    ax.set_ylim(-0.12, 0.18)
    h_iir0 = filters.sos_filter(iir.sos, imp)[0]
    ax.text(fir.delay_s + 0.4, 0.155, f"FIR center tap {fir.taps.max():.2f}, IIR $h[0]$ = {h_iir0:.2f} (clipped)",
            fontsize=5.5, ha="left", color=INK2)
    ax.set_xlim(-0.5, 27)
    ax.set_title("(e) Sway filters: impulse responses")
    ax.legend(loc="lower right")

    ax = axes[1, 2]
    z, p, _ = iir.digital_zpk
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=INK2, lw=0.6)
    ax.plot(p.real, p.imag, "x", color=ORANGE, ms=5, mew=1.2, label="poles")
    ax.plot(z.real, z.imag, "o", color=BLUE, ms=5, mfc="none", mew=1.2, label=f"{iir.order} zeros at $z=1$")
    ax.set_aspect("equal")
    ax.set_xlim(0.70, 1.04)
    ax.set_ylim(-0.12, 0.12)
    ax.set_xlabel("Re $z$")
    ax.set_ylabel("Im $z$")
    ax.set_title(f"(f) IIR poles and zeros (max $|p|$ = {np.abs(p).max():.3f})")
    ax.legend(loc="lower left", fontsize=6)
    fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.6)
    fig.savefig(out / "fig_filters.pdf")
    plt.close(fig)


def fig_time_io(plt, m, fe, out):
    """Input x[n] vs truth, and chain output vs the same chain applied to the truth (S2, phase_A)."""
    chain = fe.run(m.displacement_m, m.time_s)
    truth = fe.run(m.true_dz_m, m.time_s)
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.15), sharex=True)
    ax = axes[0]
    ax.plot(m.time_s, m.displacement_m, color=GREY, lw=0.5, label="measured $x[n]$ (30 Hz)")
    ax.plot(m.time_s, m.true_dz_m, color=BLUE, lw=0.7, label="true gallop")
    ax.set_ylabel("Height (m)")
    ax.set_title("(a) Before filtering: measured motion, S2 (sway, shake, noise)")
    ax.set_ylim(-1.3, 2.3)
    ax.legend(loc="upper left", ncol=2)
    ax = axes[1]
    ax.plot(chain.t_fir, chain.y_fir, color=BLUE, lw=0.7, label="filtered output (FIR, 7.5 Hz)")
    ax.plot(truth.t_fir, truth.y_fir, color=INK, lw=0.6, label="filtered truth")
    ax.axvspan(0, fe.settling_s() - fe.path_delay_s("fir"), color=MASK, alpha=0.6, lw=0)
    ax.text(1, -1.3, "start-up\n(discarded)", fontsize=6, color=INK2)
    ax.set_ylabel("Height (m)")
    ax.set_xlabel("Time (s); output shifted back by the 13.4 s filter delay")
    ax.set_title("(b) After filtering: sway removed, shake remains")
    ax.set_ylim(-1.4, 2.3)
    ax.legend(loc="upper right", ncol=2)
    ax.set_xlim(0, 120)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(out / "fig_time_io.pdf")
    plt.close(fig)


def fig_alerts(plt, runs, out):
    """Amplitude estimates (when available) vs truth, with true and detector alert episodes."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.25), sharex=True)
    for ax, (scenario, name) in zip(axes, (("S2_defaults", cfg.CONDUCTOR), ("S4_ice_shed", "phase_C"))):
        run = runs[scenario]
        index = [c["name"] for c in run.meta["config"]["CONDUCTORS"]].index(name)
        m = measure(run, name, cfg.STATION_FRACTION, cfg.LOCALIZATION_NOISE_PX, cfg.NOISE_SEED + index,
                    cfg.REFERENCE_WINDOW_S)
        fe = FrontEnd(run.fs, run.f1_hz(name), cfg)
        chain = fe.run(m.displacement_m, m.time_s)
        episodes = scoring.true_episodes(run, name, cfg.ICE_SHED_IS_GALLOP)
        ax.plot(run.time_s, run.columns[f"{name}_amplitude_m"], color=INK, lw=0.9, label="true size")
        for ep in episodes:
            ax.axvspan(ep["t_raise"], ep["t_clear"], color=MASK if ep["kind"] == "gallop" else YELLOW, alpha=0.6, lw=0)
        for i, path in enumerate(("fir", "iir")):
            y, t0 = fe.path_output(chain, path)
            tr = spectral.analyze(y, fe.fs_dec, t0, fe.path_delay_s(path), fe.f1_hz, cfg.STATION_FRACTION,
                                  cfg.STFT_WINDOW_S, cfg.STFT_OVERLAP, cfg.STFT_NFFT,
                                  (cfg.SEARCH_LOW_FRACTION, cfg.SEARCH_HIGH_FRACTION), cfg.MAX_MODE,
                                  fe.path_settled_s(path))
            _, eps = alerts.hysteresis(tr.t_available, tr.amp_modal_m, tr.valid, cfg.ALERT_THRESHOLD_M, cfg.ALERT_CLEAR_M)
            colour = BLUE if path == "fir" else ORANGE
            v = tr.valid
            ax.plot(tr.t_available[v], tr.amp_modal_m[v], "-o", color=colour, ms=1.8, lw=0.8,
                    label=f"{path.upper()} estimate")
            bars = [(r, (run.time_s[-1] if c is None else c) - r) for r, c in eps]
            ax.broken_barh(bars, (0.86 - 0.08 * i, 0.06), transform=ax.get_xaxis_transform(), color=colour, zorder=3)
        ax.axhline(cfg.ALERT_THRESHOLD_M, color=INK, lw=0.6, ls="--")
        ax.axhline(cfg.ALERT_CLEAR_M, color=INK2, lw=0.6, ls=":")
        top = max(1.0, np.nanmax(run.columns[f"{name}_amplitude_m"]))
        ax.set_ylim(0, top * 1.55)
        ax.set_ylabel("Amplitude (m)")
    axes[0].set_title("(a) S2, phase A: real gallop (grey band = true alarm)")
    axes[1].set_title("(b) S4, phase C: ice drop (yellow band), not gallop")
    axes[0].legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0), columnspacing=0.8, handlelength=1.5)
    axes[1].set_xlabel("Time (s); bars = alarm on (FIR upper, IIR lower)")
    axes[1].set_xlim(0, 120)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(out / "fig_alerts.pdf")
    plt.close(fig)


def fig_intro(plt, runs_dir, out):
    """What the reader is looking at: an annotated simulator frame and the 1-, 2-, and 3-loop shapes."""
    import matplotlib.image as mpimg
    run = load_run(Path(runs_dir) / "S1_clean")
    frame = 2700
    img = mpimg.imread(str(Path(runs_dir) / "S1_clean" / "frames" / f"frame_{frame:05d}.png"))
    top, bottom, right = 296, 482, 720
    fig = plt.figure(figsize=(COL_W, 2.25))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.35)
    ax = fig.add_subplot(grid[0])
    ax.imshow(img[top:bottom, :right], extent=(0, right, bottom, top))
    ax.set_xlim(0, 935)
    ax.set_ylim(bottom, top)
    ax.axis("off")
    c = run.columns
    x_edge = right - 12
    labels = (("shield wires (2)", ("shield", "shield_2")), ("phase A", ("phase_A",)), ("phase B", ("phase_B",)),
              ("phase C", ("phase_C",)))
    for text, wires in labels:
        # Wire height at the crop edge, interpolated between the 25 % and 50 % ground-truth points.
        vs = []
        for w in wires:
            u1, v1 = c[f"{w}_x025_u_px"][frame], c[f"{w}_x025_v_px"][frame]
            u2, v2 = c[f"{w}_x050_u_px"][frame], c[f"{w}_x050_v_px"][frame]
            vs.append(v1 + (v2 - v1) * (x_edge - u1) / (u2 - u1))
        y = float(np.mean(vs))
        ax.annotate(text, xy=(x_edge, y), xytext=(right + 30, y), va="center", fontsize=6.3, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.4})
    u, v = c["phase_A_x025_u_px"][frame], c["phase_A_x025_v_px"][frame]
    ax.plot(u, v, "o", ms=6, mfc="none", mec=ORANGE, mew=1.4)
    ax.annotate("tracked point (25 % of the span)", xy=(u, v + 7), xytext=(u + 40, bottom - 14), ha="left", va="center",
                fontsize=6.3, color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.7})
    ax.text(40, bottom - 14, "tower", fontsize=6.3, color=INK2, ha="center", va="center")
    ax.set_title("(a) Camera view of the left half of the span (simulated; 1 pixel \u2248 0.2 m)", fontsize=7.5)

    ax = fig.add_subplot(grid[1])
    x = np.linspace(0, 1, 300)
    for k, colour in zip((1, 2, 3), (GREY, BLUE, VIOLET)):
        offset = (3 - k) * 2.4
        ax.plot(x, np.sin(k * np.pi * x) + offset, color=colour, lw=1.2)
        ax.plot(x, -np.sin(k * np.pi * x) + offset, color=colour, lw=0.6, ls="--")
        ax.plot(0.25, np.sin(k * np.pi * 0.25) + offset, "o", color=ORANGE, ms=3.5)
        ax.text(1.02, offset, f"{k} loop{'s' if k > 1 else ''}, {k} \u00d7 0.25 Hz", fontsize=6.3, va="center",
                color=colour)
    ax.axvline(0.25, color=ORANGE, lw=0.6, ls=":")
    ax.set_xlim(0, 1.45)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["tower", "25 %", "50 %", "75 %", "tower"])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("(b) Gallop shapes: the wire swings up and down in 1, 2, or 3 loops", fontsize=7.5)
    fig.savefig(out / "fig_intro.pdf")
    plt.close(fig)


def main(argv=None):
    """Draw every report figure into project_report/figures."""
    parser = argparse.ArgumentParser(description="Draw the report figures.")
    parser.add_argument("--runs-dir", default=str(PROJECT / cfg.RUNS_DIR))
    parser.add_argument("--out", default=str(PROJECT / "project_report" / "figures"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    runs = {name: load_run(Path(args.runs_dir) / name) for name in ("S2_defaults", "S4_ice_shed")}
    run = runs[cfg.DESIGN_SCENARIO]
    index = [c["name"] for c in run.meta["config"]["CONDUCTORS"]].index(cfg.CONDUCTOR)
    m = measure(run, cfg.CONDUCTOR, cfg.STATION_FRACTION, cfg.LOCALIZATION_NOISE_PX, cfg.NOISE_SEED + index,
                cfg.REFERENCE_WINDOW_S)
    fe = FrontEnd(run.fs, run.f1_hz(cfg.CONDUCTOR), cfg)
    fig_intro(plt, args.runs_dir, out)
    fig_input_psd(plt, m, fe, out)
    fig_filters(plt, fe, out)
    fig_time_io(plt, m, fe, out)
    fig_alerts(plt, runs, out)
    for path in sorted(out.glob("*.pdf")):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
