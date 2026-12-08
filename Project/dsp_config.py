"""
dsp_config.py - Central configuration for the gallop DSP back end (gallop_dsp).

This is the DSP counterpart of config.py: it holds every tunable constant of the
discrete-time processing chain (which signal to measure, the measurement-noise
model, the anti-alias filter and decimation, the blowout-rejection high-pass filters,
the short-time Fourier estimator, and the alert and scoring rules) plus where the
figures are written. gallop_dsp, tools/design_filters.py, and
tools/evaluate_pipeline.py read these values, so a design change is made here once.

Filter edges are tied to the physics of the span: the blowout high-pass edges are
fractions of the predicted one-loop frequency f1, which each run's metadata.json
reports (about 0.25 Hz for the default Drake phase conductors). Camera shake is
NOT removed: it stays in the signal as noise, so the results show how far plain
temporal filtering can go on its own.
"""

# =============================================================================
# Signal to process
# =============================================================================
CONDUCTOR = "phase_A"            # Conductor name from the simulator's CONDUCTORS list
STATION_FRACTION = 0.25          # Span position of the tracked point; two-loop gallop has a node at midspan,
                                 # so the 25 % point moves most (ground truth logs 0.25, 0.50, 0.75)
REFERENCE_WINDOW_S = 10.0        # Rest height = median of the first seconds of the record (calm start)

# =============================================================================
# Measurement model
# =============================================================================
LOCALIZATION_NOISE_PX = 0.25     # Std. dev. of wire-localization error added to u and v (sub-pixel ridge finder)
NOISE_SEED = 522                 # Seed for the localization noise, so results repeat exactly
STABILIZE = False                # Camera shake stays in the signal and is treated as noise (project decision)

# =============================================================================
# Anti-alias filter and decimation (Kaiser-window FIR, polyphase)
# =============================================================================
DECIMATION_FACTOR = 4            # 30 fps -> 7.5 Hz; new Nyquist frequency 3.75 Hz
AA_PASS_HZ = 3.0                 # Top of the galloping band, 0.08-3 Hz [OB Table 1.3-1]
AA_STOP_HZ = 4.5                 # 7.5 - 3.0: anything above this folds onto 0-3 Hz; 3.75-4.5 Hz only folds
                                 # onto 3.0-3.75 Hz, which is above the band of interest
AA_ATTEN_DB = 60.0               # Minimum stopband attenuation (aliases at least 1000x smaller in amplitude)

# =============================================================================
# Blowout-rejection high-pass filter (edges as fractions of the one-loop frequency f1)
# =============================================================================
HP_STOP_FRACTION = 0.2           # Stopband edge 0.2 f1 (~0.05 Hz): blowout follows the mean wind, which
                                 # changes over tens of seconds [OB Sec. 7.5.7]
HP_PASS_FRACTION = 0.6           # Passband edge 0.6 f1 (~0.15 Hz): f1 itself sits well inside the passband
HP_STOP_ATTEN_DB = 40.0          # Blowout attenuated at least 100x in amplitude
HP_PASS_RIPPLE_DB = 0.5          # Gallop amplitude changed by at most ~6 % by the filter

# =============================================================================
# Spectral estimation (short-time Fourier transform on the 7.5 Hz high-passed signal)
# =============================================================================
STFT_WINDOW_S = 16.0             # Hann window length: 4 cycles of a 0.25 Hz one-loop mode; main lobe 0.125 Hz wide
STFT_OVERLAP = 0.75              # 75 % overlap -> a new estimate every 4 s
STFT_NFFT = 512                  # Zero-padded FFT length (bin spacing 7.5/512 = 0.015 Hz) for the coarse peak search
SEARCH_LOW_FRACTION = 0.6        # Peak search band [0.6 f1, 3.5 f1]: covers modes 1-3, which is where spans
SEARCH_HIGH_FRACTION = 3.5       # settle [OB Sec. 4.2], and starts at the high-pass passband edge
MAX_MODE = 3                     # Mode number estimate n = round(f / f1), limited to 1..MAX_MODE
PATH = "fir"                     # Default blowout high-pass for the headline results: "fir" or "iir"

# =============================================================================
# Alerting and scoring
# =============================================================================
ALERT_THRESHOLD_M = 0.75         # Raise when the estimated amplitude (semi-amplitude) reaches this; same as the
ALERT_CLEAR_M = 0.5              # simulator's ground-truth labels, and clear below this (hysteresis)
GALLOP_PRESENT_M = 0.25          # Frequency and mode are scored only on windows whose true amplitude is at least this
ALERT_MATCH_GRACE_S = 30.0       # An estimated alert counts as a detection if it starts within this time after a true
                                 # alert episode ends; otherwise it is a false alarm
ICE_SHED_IS_GALLOP = False       # Policy: an alert raised by an ice-shedding jump is not gallop, so a detector alert
                                 # there counts as a false alarm
WINDOW_COMPARISON_S = (8.0, 16.0, 32.0)   # STFT window lengths compared on every scenario

# =============================================================================
# Inputs and outputs
# =============================================================================
RUNS_DIR = "test_runs"           # Folder holding the simulator test runs (relative to the project folder)
DESIGN_SCENARIO = "S2_defaults"  # Run used for the signal and spectrum figures
SCENARIOS = ("S1_clean", "S2_defaults", "S3_kinematic_steps", "S4_ice_shed")
FIGURE_DIR = "figures/filter_design"   # Where tools/design_filters.py writes figures and the design summary
RESULTS_DIR = "figures/estimation"     # Where tools/evaluate_pipeline.py writes figures and the results summary
FIGURE_DPI = 150
