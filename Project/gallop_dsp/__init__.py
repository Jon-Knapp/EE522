"""
gallop_dsp - Discrete-time processing back end for camera-based gallop monitoring.

Turns the pixel track of a point on a conductor into a band-limited displacement
signal ready for spectral analysis:

    pixels (30 fps) -> metres in the span plane -> anti-alias FIR -> decimate by 4 (7.5 Hz)
                    -> blowout-rejection high-pass (Kaiser FIR or Butterworth IIR)
                    -> STFT peak: frequency, mode, amplitude every 4 s -> hysteresis alert

Modules:
    io           - load a simulator run (ground_truth.csv, metadata.json, alert_events.csv)
    measurement  - camera back-projection from pixels to metres, measurement-noise model,
                   and an analysis-only split of the measurement error into its sources
    filters      - filter design (Kaiser window, Butterworth via bilinear transform),
                   filtering, polyphase decimation, and frequency/group-delay responses
    chain        - the front end that strings the stages together
    spectral     - STFT peak estimator (frequency, mode, amplitude) and Welch PSD
    alerts       - hysteresis alert on the estimated amplitude
    scoring      - ground-truth comparison: frequency, mode, amplitude, detection, delay, false alarms

Filtering, decimation, and the Butterworth design steps are written out directly
and checked against scipy.signal in tests/test_dsp.py.
"""

__version__ = "0.1.0"
