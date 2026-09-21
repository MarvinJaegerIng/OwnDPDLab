# OwnDPDLab — Open-Source Digital Pre-Distortion Testbed

Please find the regarding publication on arXiv: https://arxiv.org/abs/2607.11612

If you having questions, feel free to write an email to the authors.

A hardware-in-the-loop DPD evaluation framework using a Xilinx RFSoC 4×2 software-defined radio. The testbed measures, trains, and evaluates polynomial and neural-network DPD models directly on real PA hardware.

## Supported Hardware
RFSoC4x2
ZCU208
ZCU111(comming soon)

## Overview

The main notebook `experiment.ipynb` covers the full workflow:

1. **RF front-end configuration** — sets Nyquist zone, NCO frequency, and output power via TCP.
2. **Signal generation** — creates a wideband OFDM test signal (up to 256-QAM).
3. **Baseline measurement** — captures the PA output without pre-distortion.
4. **DPD training** — fits a Generalized Memory Polynomial (GMP) model via least squares.
5. **Pre-distorted measurement** — applies DPD and re-measures the PA output.
6. **Publication figures** — generates AM-AM/AM-PM, PSD, and constellation plots.
7. **Metrics export** — computes NMSE, ACPR, EVM, and OOB-NMSE into a CSV table.

## Repository structure

```
experiment.ipynb           Main notebook (run this)
DPD.py                    GMP and polynomial DPD models
TransferFunction.py       RFSoC TCP interface and MLS-synchronized acquisition
SignalSource.py           OFDM baseband signal generator
cfr.py                    Crest Factor Reduction (hard/soft clipping)
Metrics.py                NMSE, EVM, ACPR, OOB-NMSE
messdaten_zone1.npz       Measurement data — Nyquist Zone 1
messdaten_zone2.npz       Measurement data — Nyquist Zone 2
Figures_Paper/            Output directory for publication-ready SVG figures
RFSoC/pynq_driver.ipynb  PYNQ driver running on the RFSoC board
RFSoC/*.hwh, *.bit        Hardware hand-off and bitstream files (upload pending)
```

## Requirements

```
pip install -r requirements.txt
```

- Python ≥ 3.10
- numpy, scipy, matplotlib

## Hardware

- **RFSoC 4×2** (Xilinx/AMD) running the companion PYNQ driver (`RFSoC/pynq_driver.ipynb`).
- .hwh and .bit have to be in the same directory as he pynq_driver.py file on the RFSoC 
- The board must be reachable at `192.168.3.1:5555` (configurable in the notebook).

- **ZCU208** also available now!

## Quick start (offline, pre-recorded data)

```bash
pip install -r requirements.txt
jupyter notebook experiment.ipynb
upload .bit,.hwh, and the server code to the RFSoC
find out the ip address of the used board and update in the RFSoC constructor
Run server code on the RFSoC
Run experiment.ipynb
```

## Build Vivado Project
1. Compile the replay engine in vitis HLS
2. Create Vivado project, containing the board file
3. In settings adding the Vitis path
4. Add the throw_last.vhd to the source file
5. run .tcl to build the project

Skip Cell 1 (hardware acquisition) and run Cell 2 directly — it loads `messdaten_zone1.npz` / `messdaten_zone2.npz` and produces all figures.

## DPD models

| Class | Description |
|-------|-------------|
| `DPD.GMP` | Generalized Memory Polynomial — aligned, leading, and lagging cross-terms |

Training solvers available via the `method` keyword: `'ls'` (default), `'tikhonov'`, `'lasso'`, `'rls'`, `'lms'`, `'robust'`.

## Note on AI assistance

Parts of the code in this repository were developed with the assistance of AI tools (Claude by Anthropic). All generated code has been reviewed and validated against hardware measurements.

## License

See [LICENSE](LICENSE).
