# Hardware-Assisted BB84 Quantum Key Distribution Simulator

An educational, reproducible **BB84 Quantum Key Distribution (QKD)** simulator combining:

- **Pure NumPy/Python BB84 Quantum Simulation** (state preparation in `Z`/`X` bases, Born-rule projective measurement, optional intercept-resend eavesdropper Eve, symmetric Pauli-Y channel noise, sifting, random sample disclosure, and QBER decisioning).
- **Optional Qiskit Educational Circuit Helper** (`qiskit==2.6.3`, without `qiskit-aer`) for inspecting single-qubit BB84 circuit diagrams and statevector probabilities.
- **ESP32 Hardware Control Panel** over USB Serial (`115200` baud, newline-terminated JSON) with SSD1306 OLED telemetry, physical RUN/EVE/RESET buttons, status LEDs, and alert buzzer.
- **Experiments E1–E6 & ML Analysis** comparing a `RandomForestClassifier` (evaluated with strict seed-disjoint train/test splitting to prevent data leakage) against a fixed `11.0%` QBER-threshold baseline.
- **Interactive Streamlit Dashboard** for live runs, ESP32 serial bridging, batch CSV export, QBER charts, and ML evaluation.

---

## Project Structure

```text
QKD_BB84_Project/
├── README.md
├── requirements.txt
├── config/
│   └── experiment_config.json
├── src/
│   ├── __init__.py
│   ├── bb84/
│   │   ├── __init__.py
│   │   ├── alice.py          # Random bit & basis (Z/X) generation + state prep
│   │   ├── bob.py            # Random basis selection & measurement
│   │   ├── eve.py            # Optional intercept-resend eavesdropper
│   │   ├── channel.py        # Simulated noisy quantum channel
│   │   ├── sifting.py        # Basis reconciliation (matching Z/X positions)
│   │   ├── qber.py           # Sample disclosure, QBER %, ACCEPT/REVIEW/ABORT
│   │   └── engine.py         # Reproducible run_experiment(...)
│   ├── hardware/
│   │   ├── __init__.py
│   │   └── serial_controller.py  # PySerial 115200-baud JSON listener & responder
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── dataset.py        # Batch runner for Experiments E1–E6 -> CSV
│   │   └── ml_classifier.py  # Random Forest vs fixed 11% QBER-threshold baseline
│   └── dashboard/
│       └── app.py            # Streamlit dashboard
├── firmware/
│   └── esp32_qkd_panel/
│       └── esp32_qkd_panel.ino   # Arduino IDE sketch for ESP32 DevKit V1
├── data/
│   └── experiments/          # Saved experiment CSVs
├── reports/                  # Generated plots and evaluation summaries
└── tests/
    └── test_bb84.py          # Pytest suite covering T1–T9
```

---

## Environment Setup (Windows 10/11, Python 3.10.8)

> **Note:** `qiskit-aer` is intentionally **not** included because recent releases dropped Python 3.10 support. All BB84 quantum simulation logic runs directly in NumPy/Python.

1. Open PowerShell in `QKD_BB84_Project/`:
   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version   # Verify Python 3.10.8
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Running Tests (`pytest`)

Run the full verification suite (`T1`–`T9`):

```powershell
pytest -v
```

---

## Running Batch Experiments & ML Evaluation

Generate the Experiments **E1–E6** dataset (`data/experiments/bb84_experiments_e1_e6.csv`) and summary QBER plot (`reports/qber_experiments_e1_e6.png`):

```powershell
python -m src.analysis.dataset
```

Train and evaluate the **Random Forest** classifier vs the fixed **11% QBER-threshold baseline** (with seed-disjoint train/test splitting):

```powershell
python -m src.analysis.ml_classifier
```

Outputs are saved to `reports/ml_evaluation_summary.json` and `reports/ml_confusion_matrices.png`.

---

## Launching the Streamlit Dashboard

```powershell
streamlit run src/dashboard/app.py
```

The dashboard provides four tabs:
1. **Manual Simulation**: Configure `n_bits`, `eve_enabled`, `intercept_fraction`, `noise_level`, `sample_fraction`, `qber_threshold`, and `seed`, plus inspect an optional single-qubit Qiskit circuit.
2. **ESP32 Serial Control**: Auto-detect COM ports, listen for ESP32 JSON commands at `115200` baud, or test JSON payloads locally without hardware attached.
3. **Experiments E1–E6**: Run multi-seed batches, view QBER bar charts with the 11% threshold line, and download CSVs.
4. **ML vs Threshold**: Run seed-disjoint Random Forest training and inspect confusion matrices, accuracy, precision, recall, F1, and feature importances.

---

## ESP32 Firmware Setup (Arduino IDE 2.x)

### Required Libraries (Arduino Library Manager)
- `Adafruit GFX Library`
- `Adafruit SSD1306`
- `ArduinoJson` (v6 or v7)

### GPIO Pin Mapping (ESP32 DevKit V1, 3.3 V Logic)

| Component | Pin | Notes |
|---|---|---|
| OLED SDA | GPIO 21 | I2C (`0x3C`, 128x64 SSD1306) |
| OLED SCL | GPIO 22 | I2C |
| RUN Button | GPIO 18 | `INPUT_PULLUP` (active LOW, debounced) |
| EVE Toggle Button | GPIO 19 | `INPUT_PULLUP` (active LOW, debounced) |
| RESET Button | GPIO 23 | `INPUT_PULLUP` (active LOW, debounced) |
| Green LED (Ready / ACCEPT) | GPIO 25 | With series resistor |
| Red LED (Alert / ABORT) | GPIO 26 | With series resistor |
| Yellow LED (Processing / REVIEW) | GPIO 27 | With series resistor |
| Active Buzzer | GPIO 32 | Triggers only on `ABORT`/`ALERT` |

### Flashing Steps
1. Open `firmware/esp32_qkd_panel/esp32_qkd_panel.ino` in **Arduino IDE 2.x**.
2. Select board **ESP32 Dev Module** (under ESP32 Arduino core) and your COM port.
3. Click **Upload** (ensure no Python serial listener or Streamlit tab holds the COM port open during upload).
4. Close the Arduino Serial Monitor before connecting from Python or Streamlit.

### USB Serial JSON Protocol (`115200` baud, newline-terminated UTF-8)
- **ESP32 -> Laptop**:
  - `{"cmd":"RUN","eve":true,"intercept_fraction":1.0,"n_bits":1000}`
  - `{"cmd":"RESET"}`, `{"cmd":"STATUS"}`, `{"cmd":"PING"}`
- **Laptop -> ESP32**:
  - `{"type":"RESULT","status":"REVIEW","qber_percent":24.6,"n_transmitted":1000,"n_sifted":497,"sample_size":100,"errors":25,"eve_enabled":true}`
- If no valid response arrives within `5000 ms`, the OLED displays `COM TIMEOUT` without fabricating any QBER value.
