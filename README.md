# 🛰️ Flood Detection using Satellite Imagery (Sen1Floods11)

An end-to-end Machine Learning and Geospatial Remote Sensing framework built with Python to automatically segment and predict flooded geographic sectors using Sentinel-1 Synthetic Aperture Radar (SAR) multi-band imagery.

---

## 🛠️ System Architecture & Workflow

The framework operates via a modular data science architecture to address the severe class imbalance typical of satellite Earth observation data:

1. **Dataset Profiling:** Scans imagery arrays dynamically to align dual-polarization source maps with ground truth target matrices.
2. **Geospatial Preprocessing:** Isolates raw backscatter decibel (dB) boundaries, clips anomalous noise spikes, and applies Min-Max normalization to standard model input scale $[0, 1]$.
3. **Feature Engineering:** Extracts specialized visual clues for every coordinate, including raw intensity, local Gaussian blurs, and Sobel edge-gradient magnitude responses.
4. **Balanced Downsampling:** Combines true flood pixels with an equal distribution of background dry land vectors to enforce class-agnostic pattern learning.
5. **Real-time Deployment Engine:** Serializes the champion model to load instantly behind an intuitive Flask web dashboard interface.

---

## 💻 Technical Tech Stack

* **Core Language:** Python 3.13+
* **Geospatial Processing:** Rasterio, NumPy
* **Computer Vision & Math Features:** OpenCV (cv2)
* **Machine Learning Pipelines:** Scikit-Learn
* **Serialization & Analytics:** Joblib, Pandas, Matplotlib
* **Web Dashboard Application:** Flask

---

## 🚀 Execution & Quick-Start Guide

### 1. Environmental Setup
Ensure you are using your active Python environment and install all core dependencies cleanly:
```bash
pip install -r requirements.txt