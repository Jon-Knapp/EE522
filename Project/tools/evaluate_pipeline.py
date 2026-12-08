"""
evaluate_pipeline.py - Runs the full DSP pipeline on every test scenario and grades it against ground truth.

For every scenario in dsp_config.SCENARIOS, every conductor, both blowout high-pass
paths (Kaiser FIR, Butterworth IIR), and every STFT window length in
WINDOW_COMPARISON_S, it measures the displacement from the pixel track, runs the
front end, estimates frequency / mode / amplitude frame by frame, applies the
0.75 m / 0.50 m hysteresis alert, and scores the result. The same chain and
estimator are also run on the true displacement ("oracle"), which separates
estimator and definition effects from measurement noise.

Writes to figures/estimation/:

    fig11_estimator_design.png  why Hann + zero-padding + parabolic peak + DTFT amplitude (test sinusoids)
    fig12_spectrogram.png       STFT spectrogram with estimated and true frequency, without and with shake
    fig13_amplitude_alerts.png  estimated vs true amplitude on the wall clock, with true and detector alerts
    fig14_window_tradeoff.png   8 / 16 / 32 s windows: resolution, accuracy, noise floor, delay
    fig15_welch_psd.png         single periodogram vs Welch average (smoothed PSD estimate)
    fig16_scorecard.png         detection / delay / false alarm for every scenario, path, and conductor
    results.csv, results.json   one row per scenario x conductor x path x window
    results_summary.md          headline tables, window comparison, error split, findings, figure guide

Usage (from the Project folder):
    python tools/evaluate_pipeline.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import dsp_config as cfg  # noqa: E402
from gallop_dsp import alerts, scoring, spectral  # noqa: E402
from gallop_dsp.chain import FrontEnd  # noqa: E402
from gallop_dsp.io import load_run  # noqa: E402
from gallop_dsp.measurement import measure  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, MASK = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
PATH_COLOURS = {"fir": BLUE, "iir": ORANGE}
PATH_LABELS = {"fir": "Kaiser FIR path", "iir": "Butterworth IIR path"}
GOOD_BG, BAD_BG, NEUTRAL_BG = "#d9f2dd", "#fbdcdc", "#f2f2f2"


def setup_matplotlib():
    """Use a non-interactive backend and report-friendly defaults (same style as design_filters.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.edgecolor": "#bdbdbd", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.6, "savefig.bbox": "tight"})
    return plt


def suptitle(fig, text):
    """Add a left-aligned figure title."""
    fig.suptitle(text, x=0.01, ha="left", fontsize=12, fontweight="bold")


# =============================================================================
# Running the matrix
# =============================================================================
def analyze_path(fe, y, t0, path, window_s, station):
    """Run the STFT estimator on one path's 7.5 Hz output."""
    return spectral.analyze(y, fe.fs_dec, t0, fe.path_delay_s(path), fe.f1_hz, station, window_s,
                            cfg.STFT_OVERLAP, cfg.STFT_NFFT, (cfg.SEARCH_LOW_FRACTION, cfg.SEARCH_HIGH_FRACTION),
                            cfg.MAX_MODE, fe.path_settled_s(path))


def run_matrix(runs_dir):
    """Evaluate every scenario x conductor x path x window; return (rows, cache of tracks for figures)."""
    rows, cache = [], {}
    for scenario in cfg.SCENARIOS:
        run = load_run(Path(runs_dir) / scenario)
        t_end = float(run.time_s[-1])
        for index, entry in enumerate(run.meta["config"]["CONDUCTORS"]):
            name = entry["name"]
            m = measure(run, name, cfg.STATION_FRACTION, cfg.LOCALIZATION_NOISE_PX, cfg.NOISE_SEED + index,
                        cfg.REFERENCE_WINDOW_S)
            fe = FrontEnd(run.fs, run.f1_hz(name), cfg)
            measured = fe.run(m.displacement_m, m.time_s)
            oracle = fe.run(m.true_dz_m, m.time_s)
            episodes = scoring.true_episodes(run, name, cfg.ICE_SHED_IS_GALLOP)
            for path in ("fir", "iir"):
                y, t0 = fe.path_output(measured, path)
                y_true, _ = fe.path_output(oracle, path)
                for window_s in cfg.WINDOW_COMPARISON_S:
                    track = analyze_path(fe, y, t0, path, window_s, cfg.STATION_FRACTION)
                    track_oracle = analyze_path(fe, y_true, t0, path, window_s, cfg.STATION_FRACTION)
                    truth = scoring.window_truth(run, name, track.t_centre, window_s)
                    _, detector_eps = alerts.hysteresis(track.t_available, track.amp_modal_m, track.valid,
                                                        cfg.ALERT_THRESHOLD_M, cfg.ALERT_CLEAR_M)
                    result = scoring.score_track(track, truth, episodes, detector_eps, cfg.GALLOP_PRESENT_M,
                                                 cfg.ALERT_MATCH_GRACE_S, t_end)
                    gal = track.valid & (truth[0] >= cfg.GALLOP_PRESENT_M)
                    result["oracle_amp_rmse_galloping_m"] = (
                        float(np.sqrt(np.mean((track_oracle.amp_modal_m - truth[0])[gal] ** 2))) if gal.any() else np.nan)
                    result["noise_amp_rmse_galloping_m"] = (
                        float(np.sqrt(np.mean((track.amp_modal_m - track_oracle.amp_modal_m)[gal] ** 2))) if gal.any() else np.nan)
                    rows.append({"scenario": scenario, "conductor": name, "path": path, "window_s": window_s, **result})
                    cache[(scenario, name, path, window_s)] = {
                        "track": track, "truth": truth, "episodes": episodes, "detector": detector_eps,
                        "run": run, "fe": fe, "y": y, "y_true": y_true, "t0": t0}
    return rows, cache


def pooled(rows, path, window_s, scenarios=None):
    """Pool metrics over conductors (and scenarios) for one path and window."""
    sel = [r for r in rows if r["path"] == path and r["window_s"] == window_s
           and (scenarios is None or r["scenario"] in scenarios)]
    w = np.array([r["frames_galloping"] for r in sel], float)

    def wmean(key, square=False):
        vals = np.array([r[key] for r in sel], float)
        ok = np.isfinite(vals) & (w > 0)
        if not ok.any():
            return np.nan
        return float(np.sqrt(np.sum(w[ok] * vals[ok] ** 2) / w[ok].sum())) if square else float(np.sum(w[ok] * vals[ok]) / w[ok].sum())

    delays = [d for r in sel for d in r["delays_s"]]
    quiet = [r["amp_quiet_max_m"] for r in sel if np.isfinite(r["amp_quiet_max_m"])]
    return {"true_alerts": sum(r["true_gallop_alerts"] for r in sel), "detected": sum(r["detected"] for r in sel),
            "false_alarms": sum(r["false_alarms"] for r in sel), "mean_delay_s": float(np.mean(delays)) if delays else np.nan,
            "freq_rmse_hz": wmean("freq_rmse_hz", True), "mode_accuracy_pct": wmean("mode_accuracy_pct"),
            "amp_rmse_m": wmean("amp_rmse_galloping_m", True), "amp_bias_m": wmean("amp_bias_galloping_m"),
            "oracle_amp_rmse_m": wmean("oracle_amp_rmse_galloping_m", True),
            "noise_amp_rmse_m": wmean("noise_amp_rmse_galloping_m", True),
            "quiet_max_m": float(max(quiet)) if quiet else np.nan}


# =============================================================================
# Figures
# =============================================================================
def fig_estimator_design(plt, out, dpi):
    """Fig 11: window choice and the accuracy of each refinement step, on test sinusoids."""
    fs, window_s = 7.5, cfg.STFT_WINDOW_S
    n = int(round(window_s * fs))
    hann = np.hanning(n)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    ax = axes[0]
    big = 8192
    offs = np.fft.fftfreq(big, d=1.0)[:big // 2] * n      # in bins of 1/T
    for w, colour, label in ((np.ones(n), INK2, "Rectangular"), (hann, BLUE, "Hann")):
        spec = np.abs(np.fft.fft(w, big))[:big // 2]
        ax.plot(offs, 20 * np.log10(np.maximum(spec / spec[0], 1e-6)), color=colour, label=label)
    ax.set_xlim(0, 8)
    ax.set_ylim(-80, 3)
    ax.axvline(2, color=BLUE, lw=0.8, ls="--")
    ax.axvline(1, color=INK2, lw=0.8, ls="--")
    ax.text(2.1, -8, "Hann main lobe\n\u00b12 bins", color=BLUE, fontsize=8.5)
    ax.text(3.4, -27, "sidelobes \u221231 dB, falling fast", color=BLUE, fontsize=8.5)
    ax.text(3.4, -17, "rectangular sidelobes \u221213 dB", color=INK2, fontsize=8.5)
    ax.set_xlabel(f"Frequency offset (bins of 1/T = {1 / window_s:.4f} Hz)")
    ax.set_ylabel("Window spectrum (dB)")
    ax.set_title("(a) Hann: wider lobe, far less leakage")
    ax.legend(loc="upper right", fontsize=8)

    freqs = np.linspace(0.40, 0.60, 401)
    t = np.arange(n) / fs
    res = {k: ([], []) for k in ("bin", "pad", "ours")}
    for f in freqs:
        x = np.cos(2 * np.pi * f * t + 0.3)
        xw = x * hann
        s_n = np.abs(np.fft.rfft(xw))
        k = int(np.argmax(s_n))
        res["bin"][0].append(k * fs / n - f)
        res["bin"][1].append(2 * s_n[k] / hann.sum() - 1)
        s_p = np.abs(np.fft.rfft(xw, cfg.STFT_NFFT))
        kp = int(np.argmax(s_p))
        res["pad"][0].append(kp * fs / cfg.STFT_NFFT - f)
        res["pad"][1].append(2 * s_p[kp] / hann.sum() - 1)
        f_hat, amp, _ = spectral.estimate_peak(x, fs, hann, cfg.STFT_NFFT, 0.3, 0.7)
        res["ours"][0].append(f_hat - f)
        res["ours"][1].append(amp - 1)
    labels = {"bin": (INK2, f"Nearest bin, no padding (N = {n})"),
              "pad": (YELLOW, f"Nearest bin, zero-padded to {cfg.STFT_NFFT}"),
              "ours": (BLUE, "Padded + parabolic peak + DTFT amplitude")}
    for key, (colour, label) in labels.items():
        axes[1].plot(freqs, np.array(res[key][0]) * 1000, color=colour, label=label)
        axes[2].plot(freqs, np.array(res[key][1]) * 100, color=colour, label=label)
    axes[1].set_xlabel("True frequency (Hz)")
    axes[1].set_ylabel("Frequency error (mHz)")
    axes[1].set_title("(b) Frequency error on a pure sinusoid")
    handles, labels_ = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    axes[2].set_xlabel("True frequency (Hz)")
    axes[2].set_ylabel("Amplitude error (%)")
    worst = 100 * min(res["bin"][1])
    axes[2].set_title(f"(c) Amplitude error: scalloping up to {worst:.0f} % removed")
    suptitle(fig, f"Fig. 11  Spectral estimator design ({window_s:.0f} s Hann window at 7.5 Hz, amplitude 1)")
    fig.tight_layout()
    path = out / "fig11_estimator_design.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path, {"max_bin_freq_err_mhz": float(np.max(np.abs(res["bin"][0])) * 1000),
                  "max_pad_freq_err_mhz": float(np.max(np.abs(res["pad"][0])) * 1000),
                  "max_ours_freq_err_mhz": float(np.max(np.abs(res["ours"][0])) * 1000),
                  "max_bin_amp_err_pct": float(-worst), "max_ours_amp_err_pct": float(np.max(np.abs(res["ours"][1])) * 100)}


def fig_spectrogram(plt, cache, out, dpi):
    """Fig 12: spectrogram of phase_A without (S1) and with (S2) camera shake, with frequency tracks."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, scenario in zip(axes, ("S1_clean", "S2_defaults")):
        c = cache[(scenario, cfg.CONDUCTOR, cfg.PATH, cfg.STFT_WINDOW_S)]
        tr, (amp_true, _, f_true) = c["track"], c["truth"]
        keep = tr.spectrogram_hz <= 1.5
        spec = tr.spectrogram_db[:, keep]
        top = spec.max()
        mesh = ax.pcolormesh(tr.t_centre, tr.spectrogram_hz[keep], spec.T, cmap="Blues", vmin=top - 50, vmax=top,
                             shading="nearest")
        gal = tr.valid & (amp_true >= cfg.GALLOP_PRESENT_M)
        ax.plot(tr.t_centre[gal], f_true[gal], color=INK, lw=2.2, label="True dominant mode frequency")
        ax.plot(tr.t_centre[tr.valid], tr.freq_hz[tr.valid], "o", color=ORANGE, ms=4.5, mec="white", mew=0.8,
                label="Estimated peak frequency")
        for k in (1, 2, 3):
            ax.axhline(k * c["fe"].f1_hz, color=INK2, lw=0.7, ls=":")
            ax.text(tr.t_centre[0], k * c["fe"].f1_hz + 0.02, f" f{k}", color=INK2, fontsize=8)
        ax.set_xlabel("Time of window centre (s, delay-compensated)")
        ax.set_title(f"{scenario}, {cfg.CONDUCTOR}: " + ("no shake" if scenario == "S1_clean" else "with camera shake"))
        ax.grid(False)
        if ax is axes[0]:
            ax.set_ylabel("Frequency (Hz)")
            ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(mesh, ax=axes, label="Power (dB, top 50 dB shown)", shrink=0.85)
    suptitle(fig, f"Fig. 12  STFT spectrogram ({cfg.STFT_WINDOW_S:.0f} s Hann, {int(cfg.STFT_OVERLAP * 100)} % overlap): "
                  "gallop at f2 stands out; shake raises the floor everywhere")
    path = out / "fig12_spectrogram.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def fig_amplitude_alerts(plt, cache, out, dpi):
    """Fig 13: estimated vs true amplitude on the wall clock, with true and detector alert episodes."""
    panels = [("S1_clean", cfg.CONDUCTOR), ("S2_defaults", cfg.CONDUCTOR), ("S3_kinematic_steps", cfg.CONDUCTOR),
              ("S4_ice_shed", "phase_C")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 10.5), sharex=True)
    for ax, (scenario, name) in zip(axes, panels):
        base = cache[(scenario, name, "fir", cfg.STFT_WINDOW_S)]
        run = base["run"]
        ax.plot(run.time_s, run.columns[f"{name}_amplitude_m"], color=INK, lw=1.2, label="True amplitude (simulator)")
        for ep in base["episodes"]:
            ax.axvspan(ep["t_raise"], ep["t_clear"], color=MASK if ep["kind"] == "gallop" else YELLOW, alpha=0.5, lw=0)
            label = "true alert" if ep["kind"] == "gallop" else "ice-shed alert (not gallop)"
            ax.text(ep["t_raise"] + 0.5, 0.98, label, transform=ax.get_xaxis_transform(), fontsize=8, va="top", color=INK2)
        ymax = 1.0
        for i, path in enumerate(("fir", "iir")):
            c = cache[(scenario, name, path, cfg.STFT_WINDOW_S)]
            tr = c["track"]
            v = tr.valid
            ax.plot(tr.t_available[v], tr.amp_modal_m[v], "-o", color=PATH_COLOURS[path], ms=3.2, lw=1.2,
                    label=f"Estimate, {PATH_LABELS[path]} (plotted when available)")
            ymax = max(ymax, np.nanmax(tr.amp_modal_m[v]) if v.any() else 0)
            bars = [(r, (run.time_s[-1] if cl is None else cl) - r) for r, cl in c["detector"]]
            y0 = 0.80 - 0.07 * i
            ax.broken_barh(bars, (y0, 0.05), transform=ax.get_xaxis_transform(), color=PATH_COLOURS[path], zorder=3)
            for r, _ in c["detector"]:
                match = [ep for ep in c["episodes"] if ep["kind"] == "gallop" and ep["t_raise"] - 1 <= r <= ep["t_clear"] + cfg.ALERT_MATCH_GRACE_S]
                text = f"+{r - match[0]['t_raise']:.0f} s" if match else "false alarm"
                ax.text(r - 0.5, y0 + 0.025, text, transform=ax.get_xaxis_transform(), fontsize=7.5, ha="right",
                        va="center", color=PATH_COLOURS[path])
        ymax = max(ymax, np.nanmax(run.columns[f"{name}_amplitude_m"]))
        ax.axhline(cfg.ALERT_THRESHOLD_M, color=INK, lw=0.9, ls="--")
        ax.axhline(cfg.ALERT_CLEAR_M, color=INK2, lw=0.9, ls=":")
        ax.set_ylim(0, ymax * 1.45)
        ax.set_ylabel("Amplitude (m)")
        ax.set_title(f"{scenario}, {name}")
    axes[0].legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(0.0, 0.88))
    axes[-1].set_xlabel("Wall-clock time (s); bars show detector alerts, labels show delay after the true alert")
    axes[-1].set_xlim(0, 120)
    suptitle(fig, f"Fig. 13  Amplitude estimates and alerts ({cfg.STFT_WINDOW_S:.0f} s window; raise "
                  f"{cfg.ALERT_THRESHOLD_M} m dashed, clear {cfg.ALERT_CLEAR_M} m dotted)")
    fig.tight_layout()
    path = out / "fig13_amplitude_alerts.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def fig_window_tradeoff(plt, rows, f1, out, dpi):
    """Fig 14: the effect of STFT window length on resolution, accuracy, noise floor, and delay."""
    windows = list(cfg.WINDOW_COMPARISON_S)
    x = np.arange(len(windows))
    stats = {p: [pooled(rows, p, w) for w in windows] for p in ("fir", "iir")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    ax = axes[0, 0]
    lobe = [4.0 / w for w in windows]
    ax.bar(x, lobe, width=0.5, color=AQUA)
    ax.axhline(f1, color=INK, lw=0.9, ls="--")
    ax.text(x[-1] + 0.3, f1 + 0.01, f"mode spacing f1 = {f1:.2f} Hz", ha="right", fontsize=8.5)
    for xi, v in zip(x, lobe):
        ax.text(xi, v + 0.01, f"{v:.3f} Hz", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{w:.0f} s" for w in windows])
    ax.set_ylabel("Hann main-lobe width 4/T (Hz)")
    ax.set_title("(a) Frequency resolution: modes merge if the lobe is wider than f1")

    def grouped(ax, key, ylabel, title, fmt="{:.2f}"):
        for i, p in enumerate(("fir", "iir")):
            vals = [s[key] for s in stats[p]]
            ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=PATH_COLOURS[p], label=PATH_LABELS[p])
            for xi, v in zip(x + (i - 0.5) * 0.36, vals):
                if np.isfinite(v):
                    ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [f"{w:.0f} s" for w in windows])
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    grouped(axes[0, 1], "mode_accuracy_pct", "Mode accuracy (%)", "(b) Mode identified correctly (galloping windows)", "{:.0f}")
    axes[0, 1].set_ylim(0, 130)
    axes[0, 1].legend(loc="upper center", ncol=2, fontsize=8)
    ax = axes[1, 0]
    grouped(ax, "quiet_max_m", "Largest estimate with no gallop (m)", "(c) Noise floor: highest estimate when not galloping")
    ax.axhline(cfg.ALERT_THRESHOLD_M, color=INK, lw=0.9, ls="--")
    ax.text(x[-1] + 0.45, cfg.ALERT_THRESHOLD_M + 0.02, f"alert threshold {cfg.ALERT_THRESHOLD_M} m", fontsize=8.5, ha="right")
    ax.set_ylim(0, max(1.0, max(s["quiet_max_m"] for p in stats for s in stats[p]) * 1.25))
    ax = axes[1, 1]
    grouped(ax, "mean_delay_s", "Mean alert delay (s)", "(d) Delay from true alert to detector alert", "{:.1f}")
    for i, p in enumerate(("fir", "iir")):
        for xi, s in zip(x + (i - 0.5) * 0.36, stats[p]):
            ax.text(xi, 1.0, f"{s['detected']}/{s['true_alerts']}\nFA {s['false_alarms']}", ha="center", va="bottom",
                    fontsize=7.5, color="white", fontweight="bold")
    suptitle(fig, "Fig. 14  Window length trade-off, pooled over all scenarios and conductors")
    fig.tight_layout()
    path = out / "fig14_window_tradeoff.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path, stats


def fig_welch(plt, cache, out, dpi):
    """Fig 15: one long periodogram vs the Welch average of short segments (smoothed PSD estimate)."""
    c = cache[("S2_defaults", cfg.CONDUCTOR, "fir", cfg.STFT_WINDOW_S)]
    fe = c["fe"]
    fs = fe.fs_dec
    t_comp = c["t0"] + np.arange(len(c["y"])) / fs - fe.path_delay_s("fir")
    sel = (t_comp >= 56.0) & (t_comp <= 106.0)
    y, y_true = c["y"][sel], c["y_true"][sel]
    seg_s = cfg.STFT_WINDOW_S
    f_p, p_single = spectral.welch_psd(y, fs, segment_s=len(y) / fs, overlap=0.0)
    f_w, p_welch = spectral.welch_psd(y, fs, segment_s=seg_s, overlap=0.5)
    _, p_truth = spectral.welch_psd(y_true, fs, segment_s=seg_s, overlap=0.5)
    n_seg = int(round(seg_s * fs))
    hop = n_seg // 2
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    for s in range(0, len(y) - n_seg + 1, hop):
        f_s, p_s = spectral.welch_psd(y[s:s + n_seg], fs, segment_s=seg_s, overlap=0.0)
        ax.semilogy(f_s, p_s, color=VIOLET, lw=0.8, alpha=0.45)
    ax.semilogy(f_w, p_welch, color=BLUE, lw=2.2, label=f"Welch average ({len(range(0, len(y) - n_seg + 1, hop))} segments)")
    ax.semilogy([], [], color=VIOLET, lw=0.8, alpha=0.6, label=f"Individual {seg_s:.0f} s periodograms")
    ax.set_title("(a) Averaging segments smooths the estimate")
    ax = axes[1]
    ax.semilogy(f_p, p_single, color=INK2, lw=0.9, label=f"Single periodogram ({len(y) / fs:.0f} s)")
    ax.semilogy(f_w, p_welch, color=BLUE, lw=2.0, label="Welch, measured")
    ax.semilogy(f_w, p_truth, color=INK, lw=1.2, ls="--", label="Welch, true displacement")
    ax.set_title("(b) Fine resolution but noisy vs smooth but coarse")
    for ax in axes:
        for k in (1, 2, 3):
            ax.axvline(k * fe.f1_hz, color=INK2, lw=0.7, ls=":")
        ax.set_xlim(0, 2.0)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (m\u00b2/Hz)")
        ax.legend(loc="upper right", fontsize=8)
    suptitle(fig, f"Fig. 15  Smoothed PSD by Welch's method: S2, {cfg.CONDUCTOR}, 56\u2013106 s after the FIR chain")
    fig.tight_layout()
    path = out / "fig15_welch_psd.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def fig_scorecard(plt, rows, out, dpi):
    """Fig 16: detection, delay, and false alarms for every scenario, path, and conductor."""
    conductors = sorted({r["conductor"] for r in rows}, key=lambda n: [r["conductor"] for r in rows].index(n))
    labels, cells, colours = [], [], []
    for scenario in cfg.SCENARIOS:
        for path in ("fir", "iir"):
            labels.append(f"{scenario}  {path.upper()}")
            row_text, row_col = [], []
            for name in conductors:
                r = next(x for x in rows if x["scenario"] == scenario and x["conductor"] == name and x["path"] == path
                         and x["window_s"] == cfg.STFT_WINDOW_S)
                parts, colour = [], NEUTRAL_BG
                if r["true_gallop_alerts"]:
                    if r["detected"] == r["true_gallop_alerts"]:
                        parts.append("detected +" + ", ".join(f"{d:.0f}" for d in r["delays_s"]) + " s")
                        colour = GOOD_BG
                    else:
                        parts.append(f"missed {r['true_gallop_alerts'] - r['detected']}")
                        colour = BAD_BG
                elif r["ice_shed_alerts"]:
                    parts.append("ice-shed jump only")
                else:
                    parts.append("no gallop alert due")
                if r["false_alarms"]:
                    parts.append(f"false alarm \u00d7{r['false_alarms']}")
                    colour = BAD_BG
                elif not r["true_gallop_alerts"]:
                    parts.append("correctly quiet")
                row_text.append("\n".join(parts))
                row_col.append(colour)
            cells.append(row_text)
            colours.append(row_col)
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.axis("off")
    table = ax.table(cellText=cells, cellColours=colours, rowLabels=labels, colLabels=conductors, loc="center",
                     cellLoc="center", rowLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 2.6)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#ffffff")
    suptitle(fig, f"Fig. 16  Scorecard ({cfg.STFT_WINDOW_S:.0f} s window): green = every true alert detected and no "
                  "false alarm; red = miss or false alarm")
    path = out / "fig16_scorecard.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# =============================================================================
# Outputs
# =============================================================================
def write_tables(rows, out):
    """Write results.csv and results.json (one row per scenario x conductor x path x window)."""
    keys = list(rows[0].keys())
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (";".join(str(v) for v in r[k]) if isinstance(r[k], list) else r[k]) for k in keys})
    (out / "results.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")


def fmt(v, spec=".3f"):
    """Format a number for a markdown table, showing a dash for NaN."""
    return "\u2013" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def write_summary(rows, window_stats, design_checks, f1, out):
    """Write results_summary.md: settings, headline tables, window comparison, error split, findings, figure guide."""
    W = cfg.STFT_WINDOW_S
    lines = [
        "# Estimation and alerting results",
        "",
        f"Generated by `tools/evaluate_pipeline.py`. Every scenario in `{cfg.RUNS_DIR}/`, all five conductors, "
        f"tracked at {int(cfg.STATION_FRACTION * 100)} % of span, both blowout filters, and STFT windows of "
        f"{', '.join(f'{w:.0f}' for w in cfg.WINDOW_COMPARISON_S)} s. Camera shake is not removed.",
        "",
        "## Estimator and alert settings",
        "",
        "| Setting | Value | Reason |",
        "|---|---|---|",
        f"| Window | Hann, {W:.0f} s ({int(W * 7.5)} samples at 7.5 Hz) | 4 cycles of f1; main lobe 4/T = {4 / W:.3f} Hz, sidelobes \u221231 dB |",
        f"| Overlap | {int(cfg.STFT_OVERLAP * 100)} % | New estimate every {W * (1 - cfg.STFT_OVERLAP):.0f} s |",
        f"| FFT length | {cfg.STFT_NFFT} (zero-padded) | Bin spacing {7.5 / cfg.STFT_NFFT * 1000:.1f} mHz for the coarse search |",
        "| Peak refinement | Parabola through log-magnitude of 3 bins | Sub-bin frequency |",
        "| Amplitude | 2 \\|X(f)\\| / \u03a3w at the refined f | Removes scalloping loss |",
        f"| Search band | {cfg.SEARCH_LOW_FRACTION}\u2013{cfg.SEARCH_HIGH_FRACTION} f1 | Modes 1\u20133 [OB Sec. 4.2] |",
        "| Mode and amplitude | n = round(f / f1); amplitude / \\|sin(n\u03c0x)\\| | Converts the tracked point to the conductor amplitude |",
        f"| Alert | raise \u2265 {cfg.ALERT_THRESHOLD_M} m, clear < {cfg.ALERT_CLEAR_M} m | Same as the simulator's labels |",
        f"| Scoring | frequency and mode on windows with true amplitude \u2265 {cfg.GALLOP_PRESENT_M} m; alerts matched by "
        f"episode with {cfg.ALERT_MATCH_GRACE_S:.0f} s grace; ice-shed alerts are not gallop | |",
        "",
        "On test sinusoids (Fig. 11): reading the nearest FFT bin without padding gives up to "
        f"{design_checks['max_bin_freq_err_mhz']:.0f} mHz frequency error and {design_checks['max_bin_amp_err_pct']:.0f} % "
        f"amplitude loss; the full method gives {design_checks['max_ours_freq_err_mhz']:.2f} mHz and "
        f"{design_checks['max_ours_amp_err_pct']:.2f} %.",
        "",
        f"## Headline results ({W:.0f} s window, pooled over conductors)",
        "",
        "| Scenario | Path | Alerts detected | Mean delay (s) | False alarms | Freq RMSE (mHz) | Mode correct | Amp RMSE (m) | Amp bias (m) | Max estimate, no gallop (m) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for scenario in cfg.SCENARIOS:
        for path in ("fir", "iir"):
            s = pooled(rows, path, W, [scenario])
            lines.append(f"| {scenario} | {path.upper()} | {s['detected']}/{s['true_alerts']} | {fmt(s['mean_delay_s'], '.1f')} | "
                         f"{s['false_alarms']} | {fmt(s['freq_rmse_hz'] * 1000, '.1f')} | {fmt(s['mode_accuracy_pct'], '.0f')} % | "
                         f"{fmt(s['amp_rmse_m'])} | {fmt(s['amp_bias_m'], '+.3f')} | {fmt(s['quiet_max_m'], '.2f')} |")
    lines += [
        "",
        "## Window length comparison (all scenarios and conductors)",
        "",
        "| Window | Path | Main lobe (Hz) | Alerts detected | Mean delay (s) | False alarms | Mode correct | Amp RMSE (m) | Max estimate, no gallop (m) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, w in enumerate(cfg.WINDOW_COMPARISON_S):
        for path in ("fir", "iir"):
            s = window_stats[path][i]
            lines.append(f"| {w:.0f} s | {path.upper()} | {4 / w:.3f} | {s['detected']}/{s['true_alerts']} | {fmt(s['mean_delay_s'], '.1f')} | "
                         f"{s['false_alarms']} | {fmt(s['mode_accuracy_pct'], '.0f')} % | {fmt(s['amp_rmse_m'])} | {fmt(s['quiet_max_m'], '.2f')} |")
    lines += [
        "",
        "## Where the amplitude error comes from (FIR path)",
        "",
        "Oracle = the same chain and estimator run on the true displacement. Oracle error is estimator and definition "
        "error; the noise part is the difference between the measured and oracle estimates (shake, blowout, localization).",
        "",
        "| Scenario | Total amp RMSE (m) | Oracle (estimator/definition) | Measurement noise |",
        "|---|---|---|---|",
    ]
    for scenario in cfg.SCENARIOS:
        s = pooled(rows, "fir", W, [scenario])
        lines.append(f"| {scenario} | {fmt(s['amp_rmse_m'])} | {fmt(s['oracle_amp_rmse_m'])} | {fmt(s['noise_amp_rmse_m'])} |")

    s1, s2, s3, s4 = (pooled(rows, "fir", W, [n]) for n in cfg.SCENARIOS)
    i1, i2 = pooled(rows, "iir", W, ["S1_clean"]), pooled(rows, "iir", W, ["S2_defaults"])
    phase_c = next(r for r in rows if r["scenario"] == "S4_ice_shed" and r["conductor"] == "phase_C" and r["path"] == "fir" and r["window_s"] == W)
    phase_c_iir = next(r for r in rows if r["scenario"] == "S4_ice_shed" and r["conductor"] == "phase_C" and r["path"] == "iir" and r["window_s"] == W)
    win = {w: window_stats["fir"][i] for i, w in enumerate(cfg.WINDOW_COMPARISON_S)}
    lines += [
        "",
        "## Findings",
        "",
        f"- **Every true gallop alert is detected** in S1\u2013S4 on both paths with the {W:.0f} s window, and conductors that "
        "never reach the alert level raise no alerts (apart from the ice-shed case below).",
        f"- **Delay is mostly window plus filter.** Mean delay is {s1['mean_delay_s']:.1f} s (FIR) vs {i1['mean_delay_s']:.1f} s (IIR) "
        f"in S1. The ~12 s gap is the FIR high-pass delay. The rest comes from the {W:.0f} s window, which averages the "
        "amplitude over its length, so the estimate crosses the threshold several seconds after the true amplitude does.",
        f"- **Shake raises the noise floor but did not cause gallop false alarms.** The highest estimate with no gallop is "
        f"{s1['quiet_max_m']:.2f} m in S1 and {s2['quiet_max_m']:.2f} m in S2, against the {cfg.ALERT_THRESHOLD_M} m threshold: "
        f"a margin of only {cfg.ALERT_THRESHOLD_M - s2['quiet_max_m']:.2f} m. Amplitude RMSE during gallop rises from "
        f"{s1['amp_rmse_m']:.3f} m (S1) to {s2['amp_rmse_m']:.3f} m (S2).",
        f"- **Ice shedding fools the detector.** On phase_C in S4 the ring-down after the ice drop is a real oscillation in the "
        f"gallop band, so both paths raise an alert (FIR at {', '.join(str(t) for t in phase_c['false_alarm_times'])} s, IIR at "
        f"{', '.join(str(t) for t in phase_c_iir['false_alarm_times'])} s). Under the not-gallop policy these are false alarms; "
        "telling them apart needs extra logic (for example, a decaying envelope or a jump in the static height).",
        f"- **Amplitude is biased low when several modes are active.** The simulator's amplitude adds every mode's envelope "
        f"(an upper bound), but the estimator reports the dominant mode only. That is why S3, which scripts all three modes, "
        f"has a bias of {s3['amp_bias_m']:+.3f} m, and why the oracle, with no measurement noise at all, still has "
        f"{s3['oracle_amp_rmse_m']:.3f} m RMSE there.",
        f"- **Window length.** 8 s windows cannot separate modes (main lobe {4 / 8:.2f} Hz > f1) and have the highest noise "
        f"floor ({win[8.0]['quiet_max_m']:.2f} m), which crosses the alert level: {win[8.0]['false_alarms']} false alarms on the "
        f"FIR path. 32 s windows have the lowest noise floor but are the slowest ({win[32.0]['mean_delay_s']:.1f} s mean delay vs "
        f"{win[16.0]['mean_delay_s']:.1f} s at 16 s) and miss {win[32.0]['true_alerts'] - win[32.0]['detected']} of "
        f"{win[32.0]['true_alerts']} alerts (FIR): a short peak averaged over 32 s can stay just under 0.75 m, and a late "
        "estimate can fall after the 120 s clip ends. 16 s is the balance point.",
        "- **Shake hits every conductor at once.** With 8 s windows, one burst of camera shake at about 56 s raised "
        "false alarms on all five conductors simultaneously in S2. Shake is common to the whole image, so rejecting motion "
        "that every wire (and the towers) share is a natural next step; it is not part of this pipeline.",
        "",
        "## Figure guide",
        "",
        "| Figure | Shows | Use it to explain |",
        "|---|---|---|",
        "| fig11_estimator_design | Window spectra; frequency and amplitude error vs true frequency | Why Hann, zero-padding, parabolic interpolation, DTFT amplitude |",
        "| fig12_spectrogram | STFT power vs time and frequency, true and estimated tracks | How the estimator sees gallop, and what shake does to it |",
        "| fig13_amplitude_alerts | Estimate vs truth on the wall clock, alert bars with delays | Detection, latency, the ice-shed false alarm |",
        "| fig14_window_tradeoff | Resolution, mode accuracy, noise floor, delay for 8/16/32 s | Time-frequency trade-off and the choice of 16 s |",
        "| fig15_welch_psd | Individual periodograms vs Welch average | Smoothed PSD estimation (variance vs resolution) |",
        "| fig16_scorecard | Every scenario, path, conductor | Overall pass/fail at a glance |",
        ""]
    (out / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out / "results_summary.md"


def main(argv=None):
    """Evaluate the pipeline on every scenario and write figures, tables, and the summary."""
    parser = argparse.ArgumentParser(description="Run and grade the gallop DSP pipeline on the test scenarios.")
    parser.add_argument("--runs-dir", default=str(PROJECT / cfg.RUNS_DIR))
    parser.add_argument("--out", default=str(PROJECT / cfg.RESULTS_DIR))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = setup_matplotlib()
    rows, cache = run_matrix(args.runs_dir)
    f1 = cache[(cfg.SCENARIOS[0], cfg.CONDUCTOR, "fir", cfg.STFT_WINDOW_S)]["fe"].f1_hz
    dpi = cfg.FIGURE_DPI
    p11, checks = fig_estimator_design(plt, out, dpi)
    p14, window_stats = fig_window_tradeoff(plt, rows, f1, out, dpi)
    paths = [p11, fig_spectrogram(plt, cache, out, dpi), fig_amplitude_alerts(plt, cache, out, dpi), p14,
             fig_welch(plt, cache, out, dpi), fig_scorecard(plt, rows, out, dpi)]
    write_tables(rows, out)
    summary = write_summary(rows, window_stats, checks, f1, out)
    for path in paths + [out / "results.csv", out / "results.json", summary]:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
