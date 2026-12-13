# Lane Line Detection

## 🚗 Project Overview

This project implements a **lane line detection system in Python** using **OpenCV** and **NumPy**. It processes road video frames to detect white and yellow lane markings, fits smoothed quadratic lane curves, highlights the drivable lane area, and estimates curvature radius and lateral lane offset.

This repository includes:
- **Core detection pipeline & CLI** (`main.py`)
- **Interactive desktop GUI** (`gui.py`) with live parameter sliders, seeking, and `.mp4` export
- **Sample test videos** (`challenge1.mp4`–`challenge3.mp4`) and a sample output image (`debug_out.png`)

![Sample lane detection output](debug_out.png)

---

## 🎯 Use Cases

Lane detection is a core building block for:
- Advanced Driver Assistance Systems (ADAS)
- Lane departure warning systems
- Road geometry estimation
- Autonomous and semi-autonomous driving pipelines

---

## 🛠️ Technologies & Libraries

- **Python 3**
- **OpenCV** (`opencv-python`) — image preprocessing, Canny edge detection, Hough transform, and video I/O
- **NumPy** (`numpy`) — array operations and polynomial curve fitting
- **Pillow** (`Pillow`) — frame rendering in the Tkinter GUI
- **Tkinter** (Python standard library) — desktop GUI interface
- **MoviePy** *(optional)* — alternative video writer in `main.py` (automatically falls back to OpenCV)

---

## 📂 Repository Contents

```text
├── main.py            # Core lane detection pipeline and CLI runner
├── gui.py             # Tkinter GUI with live parameter tuning and video export
├── requirements.txt   # Python dependencies
├── challenge1.mp4     # Sample test video (default)
├── challenge2.mp4     # Sample test video
├── challenge3.mp4     # Sample test video
├── debug_out.png      # Sample output frame
├── .gitignore         # Ignores venv, caches, and OS files
└── README.md          # Project documentation
```

---

## ▶️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/yuvrajsikarwar007-source/Lane-Line-Detection.git
cd Lane-Line-Detection
```

### 2. Install Dependencies

Create and activate a virtual environment (recommended), then install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate      # macOS / Linux
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

> **Note (Linux):** If Tkinter is not included with your Python installation, install your distro's `python3-tk` package.

### 3. Run via CLI (`main.py`)

Process the default video (`challenge1.mp4` -> `processed_output.mp4`):

```bash
python main.py
```

Or specify custom input and output paths:

```bash
python main.py --input challenge2.mp4 --output out2.mp4
```

Run `python main.py --help` to see all CLI options.

### 4. Run with the GUI (`gui.py`)

Launch the interactive desktop viewer (loads `challenge1.mp4` by default):

```bash
python gui.py
```

In the GUI you can:
- Open any `.mp4` / `.avi` video file and scrub with the seek bar
- Compare the original and processed streams side-by-side
- Tune Canny, Hough, Gaussian blur, CLAHE, and smoothing parameters live
- Export the processed video to `.mp4`
