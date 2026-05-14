# Real-Time Stereo Vision Depth Estimator

This project implements a **Stereo Vision Pipeline** that enables a computer to perceive depth using two standard webcams. By mimicking human binocular vision, the system identifies target objects and calculates their distance from the camera in real-time.

---

## 🚀 Features
* **Dual-Camera Synchronization:** Captures simultaneous frames from two external webcams.
* **Stereo Calibration & Rectification:** Corrects lens distortion and aligns image pairs for accurate horizontal scanline matching.
* **Robust Object Detection:** Uses **HSV Color Filtering** and **Contour Analysis** to isolate targets regardless of lighting variations.
* **Real-Time Depth Calculation:** Outputs physical distance in centimeters using geometric triangulation.

---

## 🛠️ Technical Pipeline
The project follows a three-stage workflow to transform raw pixels into spatial data:

1.  **Calibration:** Calculating intrinsic (focal length, distortion) and extrinsic (baseline, rotation) parameters using a chessboard pattern.
2.  **Rectification:** Warping the images so that corresponding pixels in the left and right frames lie on the same horizontal row.
3.  **Depth Analysis:** Identifying the target's centroid in both frames to calculate **Disparity** and applying the triangulation formula.

---

## 📐 The Mathematics of Depth
The system calculates the depth ($Z$) using the following triangulation formula:

$$Z = \frac{B \times f}{x_L - x_R}$$

* **$B$ (Baseline):** The physical distance between the two camera centers.
* **$f$ (Focal Length):** The distance from the lens to the sensor (in pixels).
* **$x_L - x_R$ (Disparity):** The horizontal pixel shift of the object between the two frames.

---

## 📦 Prerequisites
Ensure you have the following Python libraries installed:
```bash
pip install opencv-python numpy matplotlib
