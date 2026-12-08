"""
test_dsp.py - Checks the gallop_dsp back end against scipy.signal and against its own specifications.

The filtering, decimation, and Butterworth design are written out by hand in
gallop_dsp/filters.py so each step can be explained; these tests make sure they
agree with scipy's reference implementations, that every filter meets the
specification in dsp_config.py on a dense frequency grid, and that the camera
back-projection inverts the simulator's camera exactly.
"""

import numpy as np
import pytest
from scipy import signal

import dsp_config
from gallop_dsp import filters
from gallop_dsp.chain import FrontEnd
from gallop_dsp.measurement import backproject_to_plane, unshake_pixels
from gallop_sim.camera import PinholeCamera
from gallop_sim.degrade import transform_points

FS = 30.0
F1 = 0.2518   # Default Drake phase conductor, one-loop frequency


@pytest.fixture(scope="module")
def front_end():
    """The default front end for a 30 fps run of the default span."""
    return FrontEnd(FS, F1, dsp_config)


def test_kaiser_formulas_match_scipy():
    """Kaiser's beta and length formulas should match scipy.signal.kaiserord (rounded up to odd)."""
    for atten, width_hz, fs in ((60.0, 1.5, 30.0), (40.0, 0.1, 7.5)):
        n_ref, beta_ref = signal.kaiserord(atten, width_hz / (fs / 2))
        assert filters.kaiser_beta(atten) == pytest.approx(beta_ref)
        assert filters.kaiser_length(atten, width_hz, fs) in (n_ref, n_ref + 1)


def test_fir_filters_meet_their_specs(front_end):
    """Both Kaiser FIR designs must meet their attenuation (and ripple) specs on a dense grid."""
    aa = front_end.antialias
    ripple, atten = filters.measure_fir("lowpass", aa.taps, aa.fs, aa.pass_hz, aa.stop_hz, points=40001)
    assert atten >= dsp_config.AA_ATTEN_DB
    hp = front_end.hp_fir
    ripple, atten = filters.measure_fir("highpass", hp.taps, hp.fs, hp.pass_hz, hp.stop_hz, points=40001)
    assert atten >= dsp_config.HP_STOP_ATTEN_DB and ripple <= dsp_config.HP_PASS_RIPPLE_DB


def test_fir_taps_are_symmetric_so_phase_is_linear(front_end):
    """Type I linear phase needs odd length and h[n] = h[N - 1 - n]."""
    for design in (front_end.antialias, front_end.hp_fir):
        assert design.numtaps % 2 == 1
        assert np.allclose(design.taps, design.taps[::-1])


def test_fir_filter_matches_lfilter():
    """Direct-form FIR filtering should match scipy.signal.lfilter."""
    rng = np.random.default_rng(0)
    x, h = rng.standard_normal(500), rng.standard_normal(31)
    assert np.allclose(filters.fir_filter(h, x), signal.lfilter(h, [1.0], x))


@pytest.mark.parametrize("length", [400, 401, 403])
def test_polyphase_decimation_matches_filter_then_downsample(length):
    """Polyphase decimation should equal filtering every sample and keeping every 4th, and scipy's upfirdn."""
    rng = np.random.default_rng(1)
    x, h = rng.standard_normal(length), rng.standard_normal(75)
    y = filters.decimate_polyphase(h, x, 4)
    assert np.allclose(y, filters.fir_filter(h, x)[::4])
    assert np.allclose(y, signal.upfirdn(h, x, up=1, down=4)[:len(y)])


def test_sos_filter_matches_sosfilt(front_end):
    """Transposed direct form II biquads should match scipy.signal.sosfilt."""
    x = np.random.default_rng(2).standard_normal(600)
    sos = front_end.hp_iir.sos
    assert np.allclose(filters.sos_filter(sos, x), signal.sosfilt(sos, x))


def test_bilinear_butterworth_matches_scipy(front_end):
    """The hand-built bilinear-transform design should equal scipy.signal.butter with the same order and cutoff."""
    iir = front_end.hp_iir
    ref = signal.butter(iir.order, iir.cutoff_hz, "highpass", fs=iir.fs, output="sos")
    f = np.linspace(0.001, iir.fs / 2, 2000)
    assert np.allclose(filters.sos_response(iir.sos, iir.fs, f), filters.sos_response(ref, iir.fs, f), atol=1e-9)
    order, _ = signal.buttord(iir.pass_hz, iir.stop_hz, iir.ripple_db, iir.atten_db, fs=iir.fs)
    assert iir.order == order


def test_butterworth_meets_spec_and_is_stable(front_end):
    """The IIR high-pass must meet ripple and attenuation and have every pole inside the unit circle."""
    iir = front_end.hp_iir
    f = np.linspace(0.0005, iir.fs / 2, 40001)
    ripple, atten = filters.check_spec(filters.db(filters.sos_response(iir.sos, iir.fs, f)), f, "highpass",
                                       iir.pass_hz, iir.stop_hz)
    assert ripple <= iir.ripple_db + 1e-6 and atten >= iir.atten_db
    assert np.all(np.abs(iir.digital_zpk[1]) < 1.0)
    assert np.allclose(iir.digital_zpk[0], 1.0)   # all zeros at z = 1 (DC blocked)


def test_backprojection_inverts_the_camera():
    """Projecting points in a conductor plane and back-projecting them should return the same heights."""
    cam = PinholeCamera(1280, 720, 65.0, (125.0, -210.0, 8.0), (125.0, 0.0, 24.0))
    points = np.array([[62.5, 4.88, 22.0], [62.5, 4.88, 25.5], [187.5, 4.88, 18.0]])
    uv, _, _ = cam.project(points)
    x, z = backproject_to_plane(uv[:, 0], uv[:, 1], cam.intrinsic_matrix(), cam.R, cam.t, 4.88)
    assert np.allclose(x, points[:, 0]) and np.allclose(z, points[:, 2])


def test_unshake_inverts_the_simulator_shake():
    """unshake_pixels should undo the rotation-plus-translation applied by the simulator's camera shake."""
    import cv2
    uv = np.array([[100.0, 200.0], [640.0, 360.0], [1200.0, 50.0]])
    dx, dy, rot = 1.7, -0.9, 0.08
    matrix = cv2.getRotationMatrix2D((640.0, 360.0), rot, 1.0)
    matrix[:, 2] += (dx, dy)
    shaken = transform_points(uv, matrix)
    u0, v0 = unshake_pixels(shaken[:, 0], shaken[:, 1], dx, dy, rot, 1280, 720)
    assert np.allclose(np.column_stack([u0, v0]), uv)


def test_chain_passes_gallop_and_rejects_blowout(front_end):
    """A 2 f1 gallop sinusoid should pass at nearly full amplitude; a 0.03 Hz swing should be removed."""
    t = np.arange(0, 240, 1 / FS)
    gallop = 1.0 * np.sin(2 * np.pi * 2 * F1 * t)
    swing = 2.0 * np.sin(2 * np.pi * 0.03 * t)
    out_g = front_end.run(gallop, t)
    out_s = front_end.run(swing, t)
    steady = out_g.t_fir > 120
    assert np.max(np.abs(out_g.y_fir[steady])) == pytest.approx(1.0, abs=0.03)
    assert np.max(np.abs(out_s.y_fir[steady])) < 0.03
    assert np.max(np.abs(out_s.y_iir[out_s.t_iir > 120])) < 0.03


# =============================================================================
# Spectral estimation, alerts, and scoring
# =============================================================================
from gallop_dsp import alerts, scoring, spectral  # noqa: E402


@pytest.mark.parametrize("f_true", [0.25, 0.4321, 0.5, 0.7177])
def test_peak_estimator_is_accurate_off_bin(f_true):
    """A pure off-bin sinusoid should be estimated within 1 mHz and 0.5 % amplitude."""
    fs, n = 7.5, 120
    t = np.arange(n) / fs
    x = 0.8 * np.cos(2 * np.pi * f_true * t + 1.1)
    f_hat, amp, _ = spectral.estimate_peak(x, fs, np.hanning(n), 512, 0.15, 0.9)
    assert f_hat == pytest.approx(f_true, abs=1e-3)
    assert amp == pytest.approx(0.8, rel=5e-3)


def test_analyze_reports_mode_and_modal_amplitude():
    """A one-loop sinusoid seen at 25 % of span should give mode 1 and amplitude / sin(pi/4)."""
    fs, f1 = 7.5, 0.25
    y = 0.5 * np.sin(2 * np.pi * f1 * np.arange(0, 120, 1 / fs))
    track = spectral.analyze(y, fs, 0.0, 0.0, f1, 0.25, 16.0, 0.75, 512)
    assert np.all(track.mode == 1)
    assert np.allclose(track.amp_modal_m, 0.5 / np.sin(np.pi / 4), rtol=1e-2)
    assert np.allclose(np.diff(track.t_available), 4.0)


def test_welch_matches_scipy():
    """The hand-written Welch PSD should match scipy.signal.welch with a periodic Hann window."""
    x = np.random.default_rng(3).standard_normal(900)
    f, p = spectral.welch_psd(x, 7.5, segment_s=16.0, overlap=0.5)
    f_ref, p_ref = signal.welch(x, fs=7.5, window="hann", nperseg=120, noverlap=60, detrend=False)
    assert np.allclose(f, f_ref) and np.allclose(p, p_ref)


def test_hysteresis_raises_and_clears_once():
    """Values crossing 0.75 then hovering between 0.5 and 0.75 should give one alert episode."""
    t = np.arange(10.0)
    v = np.array([0.1, 0.8, 0.7, 0.6, 0.74, 0.55, 0.4, 0.3, 0.8, 0.2])
    valid = np.array([True] * 10)
    states, eps = alerts.hysteresis(t, v, valid, 0.75, 0.5)
    assert eps == [(1.0, 6.0), (8.0, 9.0)]
    assert states.tolist() == [False, True, True, True, True, True, False, False, True, False]


def test_alert_matching_counts_detections_delays_and_false_alarms():
    """A detector alert overlapping a true episode is a detection; one elsewhere is a false alarm."""
    truth = [{"t_raise": 80.0, "t_clear": 100.0, "kind": "gallop"},
             {"t_raise": 95.0, "t_clear": 106.0, "kind": "ice_shed"}]
    detector = [(92.0, 115.0), (20.0, 30.0)]
    detected, delays, false_alarms = scoring.match_alerts(truth, detector, 30.0, 120.0)
    assert detected == [True] and delays == [12.0] and false_alarms == [(20.0, 30.0)]
