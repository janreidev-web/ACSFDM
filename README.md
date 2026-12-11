# ACSFDM Camera Vision & Gridline Robot Controller

Camera vision system for the **Automated Corn Seed and Fertilizer Dispensing Machine (ACSFDM)** based on the thesis *Development of an Automated Corn Seed and Fertilizer Dispensing Machine for Corn Planting*.

It projects calibrated real-world planting gridlines onto live or simulated camera video, tracks robot motion in **On-board** (angled/downward Bird's-Eye IPM optical flow) or **Overhead** (top-down ArUco marker / color tracking) mode, **stops the robot at each planting checkpoint**, and triggers the ESP32 **dibble + seed / fertilizer dispensing sequence**.

## Thesis Planting Sequence & Dimensions Implemented

- **Row gridline spacing:** `33 cm` between planting rows
- **Seed modes (ON/OFF + HYBRID/OPV buttons):**
  - `HYBRID`: **1 seed per hole**
  - `OPV`: **3 seeds per hole**
- **Checkpoint cycle (Thesis Flowchart):**
  1. Reach Seed point (`S_n`) -> **STOP** -> `DIBBLE` hole -> `DISPENSE_SEED` (verified by proximity sensor)
  2. Move forward **7 inches (`17.78 cm`)** to Fertilizer point (`F_n`)
  3. **STOP** -> `DIBBLE` hole -> `DISPENSE_FERTILIZER` (`~4 g` solid pellet fertilizer)
  4. Move forward **33 cm** to next Seed point (`S_{n+1}`, total hole pitch `50.78 cm` ≈ `50 cm`)
  5. **End-of-planting-line detection:** stops automatically at `line_length_cm` or upon detecting a red end-of-line marker / ArUco `ID 49`, and notifies the farmer to reposition to the next `33 cm` row.

## Project Structure

- `acsfdm/config.py` — Thesis parameters and mount configs
- `acsfdm/calibration.py` — Planar ground homography, 4-point calibration, and Bird's-Eye IPM transform
- `acsfdm/state_machine.py` — Thesis flowchart state machine (`STOP` -> `DIBBLE` -> `SEED` -> `+7"` -> `FERTILIZER` -> `+33 cm` -> `LINE_END`)
- `acsfdm/vision_tracker.py` — Dual-mode vision tracker (`OnboardVisionTracker` + `OverheadVisionTracker`)
- `acsfdm/grid_overlay.py` — Perspective/top-down gridline, checkpoint, nozzle reticle, and HUD renderer
- `acsfdm/simulator.py` — Realistic soil + planted holes + ArUco robot simulator for both camera modes
- `acsfdm/esp32_bridge.py` — ESP32 command/telemetry bridge (`sim`, Wi-Fi `tcp`, optional USB `serial`)
- `acsfdm/server.py` & `acsfdm/static/` — FastAPI live MJPEG dashboard with 4-point UI calibration and CSV export
- `firmware/esp32_acsfdm/esp32_acsfdm.ino` — ESP32 Arduino sketch (Wi-Fi AP + Serial + proximity ISR + servos + buzzer)
- `tools/generate_markers.py` — Generates printable ArUco tags and calibration PDF (`output/markers/`)
- `run_app.py` — Launches the web dashboard (`http://127.0.0.1:8000`)
- `run_cv_window.py` — Launches a lightweight local OpenCV window (no browser)

## Quick Start

1. **Install dependencies** (note OpenCV, FastAPI, Uvicorn, Pillow, ReportLab, Pytest are already used; install `pyserial` only if using USB Serial):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Run the Web Vision Dashboard (Simulator by default):**
   ```powershell
   python run_app.py
   ```
   Open `http://127.0.0.1:8000` in your browser and press **Start / Resume**.

3. **Run with a Live USB Webcam:**
   ```powershell
   python run_app.py --source webcam --webcam-index 0 --camera-mode onboard
   ```
   Or switch sources live in the dashboard under **Video Source & Calibration**.

4. **Run the Native OpenCV Window:**
   ```powershell
   python run_cv_window.py --camera-mode overhead
   ```

5. **Generate Printable ArUco Markers (for Overhead tracking):**
   ```powershell
   python tools/generate_markers.py
   ```

6. **Run Automated Tests:**
   ```powershell
   pytest -v
   ```
