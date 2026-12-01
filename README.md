# EE 522: Discrete Time Processing
 
Portland State University, Fall 2026. Jon Knapp.
 
Eight homework assignments and a course project. Each homework applies discrete-time filter design
to a real signal (stock prices, neural recordings, gait sensors, phone video and ECG) and is a
Jupyter notebook, most with an exported PDF or HTML report. The project is a camera-based monitor for
galloping transmission-line conductors. Its first stage, a synthetic video simulator with exact
ground truth, is in [`Project/`](Project).
 
## Homework
 
| # | Assignment | What it does | Notebook | Report |
|---|---|---|---|---|
| 1 | **Trend Following** | Estimates the trend of Nike (NKE) daily closing prices since 1994 with a causal 2nd-order Butterworth lowpass on the log price, then compares trend following against buy and hold | [notebook](Homework%201/Homework%201%20Trend%20Following%20.ipynb) | [HTML](Homework%201/Homework%201%20Trend%20Following%20.html) |
| 2 | **Microelectrode Recording Detection** | Removes low-frequency drift from a microelectrode recording with a 4th-order Butterworth highpass so action potentials can be found with a threshold; examines edge effects and the distribution of maxima | [notebook](Homework%202/Microelectrode%20Recording%20Detection.ipynb) | [HTML](Homework%202/Microelectrode%20Recording%20Detection.html) |
| 3 | **Frequency Response** | Derives the frequency response of nine impulse responses (FIR, IIR, constant and sinusoidal) and classifies each filter | [notebook](Homework%203/Frequency%20Response.ipynb) | [PDF](Homework%203/Frequency_Response.pdf), [HTML](Homework%203/Frequency_Response.html) |
| 4 | **Leg Agility Filter** | Finds velocity maxima and minima in five leg-agility recordings with a zero-phase 8 Hz Butterworth lowpass, its cutoff set from each signal's 95 % power frequency | [notebook](Homework%204/Leg%20Agility%20Filter.ipynb) | [PDF](Homework%204/Leg_Agility_Filter.pdf) |
| 5 | **Turn Detection** | Detects 180° turns in wearable gyroscope yaw rate (two subjects, seven sensors) with zero-phase Butterworth lowpass filters and Otsu thresholding, and reports each turn's count, direction and duration | [notebook](Homework%205/Turn%20Detection.ipynb) | [PDF](Homework%205/Turn_Detection.pdf) |
| 6 | **Non-negative FIR Filter Design** | Designs rectangular, triangular and binomial smoothers with unit DC gain, relates cutoff to filter length, builds a highpass by subtraction, and compares ways of handling the edges | [notebook](Homework%206/Non-negative%20FIR%20Filter%20Design.ipynb) | [PDF](Homework%206/Non-negative%20FIR%20Filter%20Design.pdf) |
| 7 | **Optical Heart Rate** | Estimates pulse rate from phone videos of a fingertip (photoplethysmography): per-channel RGB means, a bandpass filter, Welch PSDs and a test for whether a pulse is present | [notebook](Homework%207/Optical_Heart_Rate_updated.ipynb) | [PDF](Homework%207/EE522_HW7_Optical_Heart_Rate.pdf) |
| 8 | **ECG Detection** | Detects R peaks in three long ambulatory ECG recordings with a bandpass filter and peak detector, handles clipping and movement artifact, and reports the misdetection rate from the RR intervals | [notebook](Homework%208/Homework_8_ECG_Detection.ipynb) | [PDF](Homework%208/EE522_HW8_ECG_Detection.pdf) |
 
## Project: Conductor Gallop Monitoring
 
The goal is a camera that watches a transmission span and alerts engineers when conductor gallop
exceeds a threshold. Real gallop footage is rare and never comes with ground truth, so the work is
staged:
 
1. **Synthetic 2D video** (done): physics-driven gallop (Den Hartog model, calibrated to EPRI's
   *Orange Book*) on a 230 kV tower, rendered through a calibrated pinhole camera with weather and
   camera nuisances, plus per-frame ground truth and alert labels.
2. **3D rendering** (planned): more realistic perspective, lighting and backgrounds.
3. **Physical bench rig** (planned): a tensioned wire excited by a fan or shaker, filmed with a real camera.
[`Project/README.md`](Project/README.md) covers the physics, configuration, outputs, usage and
references. [`Project/SOURCE_MAP.md`](Project/SOURCE_MAP.md) gives the source and checks for every
tower, shield-wire and conductor value.
 
## Selected results
 
- **HW 1:** trend following with a 1000-day cutoff raised the 5th-percentile one-year return from
  −31.61 % (buy and hold) to −26.53 %.
- **HW 7:** a clear pulse in `Me7-iP.MOV` and in my own recording (`IMG_1133.MOV`), with green and
  red the most useful channels and blue the least. In `NotMe7-iP.MOV` no channel passed the
  presence test.
- **HW 8:** misdetection rates of 2.14 %, 2.28 % and 1.41 % on recordings P01, P02 and P03.
## Setup
 
Python 3.10 or newer. The homework notebooks need:
 
```bash
pip install numpy scipy matplotlib pandas jupyter soundfile opencv-python yfinance
```
 
`soundfile` is for Homework 2, `opencv-python` for Homework 7 and `yfinance` for Homework 1. The
project has its own requirements. From the `Project` folder:
 
```bash
pip install -r requirements.txt
python main.py --summary-only   # physics summary and Orange Book checks
python main.py                  # full default run
pytest                          # tests
```
 
### Data
 
Each notebook reads its data from its own folder, so run it from there.
 
| Homework | Data | Where |
|---|---|---|
| 1 | `NKE.csv` (downloaded with `yfinance`) | In git |
| 2 | `Henderson2.wav` | In git |
| 4 | `Leg Agility/Signal01–05.txt` | In git |
| 5 | `Turns/S1-*.txt`, `Turns/S2-*.txt` | In git |
| 7 | `Me7-iP.MOV`, `NotMe7-iP.MOV`, `IMG_1133.MOV` and their cached `*_rgb.npz` channel means | In git |
| 8 | `P01_ecg`, `P02_ecg`, `P03_ecg` (`.npz` and `.mat`) | [Release `hw8-ecg-data`](https://github.com/Jon-Knapp/EE522/releases/tag/hw8-ecg-data) |
 
The three ECG recordings are 48 hours each, about 346 MB per file, which is too large for git. They are in
the [`hw8-ecg-data` release](https://github.com/Jon-Knapp/EE522/releases/tag/hw8-ecg-data) as `EE522_HW8_ECG_recordings.zip`. Download it and unzip it into
`Homework 8/`, next to the notebook:
 
```bash
cd "Homework 8"
curl -LO https://github.com/Jon-Knapp/EE522/releases/download/hw8-ecg-data/EE522_HW8_ECG_recordings.zip
unzip EE522_HW8_ECG_recordings.zip
```
 
The notebook reads the `.npz` files. The `.mat` files hold the same samples for MATLAB.
 
`.mat`, `.npz` and `.mp4` files are git-ignored. The project's videos are written to
`Project/output/`. Only a sample run's frames, ground truth and metadata are committed.
 
## Repository layout
 
```
Homework 1/   Trend Following: notebook, HTML export, NKE.csv, trend plots
Homework 2/   Microelectrode Recording Detection: notebook, HTML export, Henderson2.wav, figures
Homework 3/   Frequency Response: notebook, PDF and HTML exports
Homework 4/   Leg Agility Filter: notebook, PDF, Leg Agility/ signals
Homework 5/   Turn Detection: notebook, PDF, Turns/ gyroscope data
Homework 6/   Non-negative FIR Filter Design: notebook, PDF, previous version
Homework 7/   Optical Heart Rate: notebook, PDF, videos and cached RGB means
Homework 8/   ECG Detection: notebook, PDF (recordings in the hw8-ecg-data release)
Project/      Conductor gallop simulator
  config.py         all tunable constants
  main.py           command-line entry point
  gallop_sim/       physics, wind, scene, camera, rendering, degradations, ground truth
  tests/            pytest suite
  tools/            ground-truth plotting
  output/           sample run (frames, ground_truth.csv, alert_events.csv, metadata.json)
  README.md, SOURCE_MAP.md, requirements.txt
LICENSE       MIT
```
 
## AI use
 
Claude (Anthropic) was used throughout this course, under my direction and review. Homeworks 2–8
each contain an AI disclosure listing how it was used: mainly code generation, Markdown, filter and
detector design suggestions, and checking my work and my logic. Claude also helped write the
project's simulator code and documentation, and drafted this README. Design decisions, parameter
choices and conclusions are mine. Each notebook explains the reasoning behind them.
 
## License
 
The code and write-ups are released under the [MIT License](LICENSE), © 2026 Jon Knapp. Data
supplied for the assignments by the course (and NKE price data from Yahoo Finance) belongs to its
original owners and is included only so the notebooks run.
 
 