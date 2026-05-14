# Automatic License Plate Recognition (ALPR) System
## Machine Vision Course Project: Enhancement & Evaluation

## 📌 Project Overview
This repository contains the design, implementation, and evaluation of an **Automatic License Plate Recognition (ALPR)** system. As specified in the project guidelines from **"Screenshot 2026-01-06 223655.png"**, this project goes beyond a standard implementation by introducing a specific innovative improvement to the ALPR pipeline to enhance accuracy, speed, or robustness.

## 🛠️ The Pipeline
The system follows a modular machine vision architecture:
1.  **Vehicle/Plate Detection:** Utilizing **YOLOv8** for real-time object localization.
2.  **Innovative Improvement:** [INSERT YOUR IMPROVEMENT HERE, e.g., *Implemented Adaptive Thresholding for better night-time recognition*].
3.  **Character Recognition (OCR):** Powered by **EasyOCR** for extracting alphanumeric text from the detected plates.

## 🚀 Key Improvements
Based on the requirements in **"Screenshot 2026-01-06 223655.png"**, I focused on the following enhancement:
*   **[Area of Improvement]:** (e.g., Pre-processing)
*   **Description:** (e.g., I added a Gaussian Blur and Canny Edge detection step to sharpen the plate image before it reaches the OCR engine, reducing noise in low-resolution images.)

## 📂 Repository Structure
*   `main_colab.ipynb`: The primary notebook for running the system in Google Colab.
*   `models/`: Contains the YOLOv8 weights (e.g., `yolov8n.pt`).
*   `data/`: Placeholder for the test dataset (linked via Google Drive).
*   `results/`: Sample output images with bounding boxes and recognized text.

## ⚙️ Installation & Usage

### Running on Google Colab
1.  Upload your dataset to Google Drive (e.g., in a folder named `random_images`).
2.  Open the notebook in Google Colab and enable the **T4 GPU** runtime.
3.  Run the setup cell to install dependencies:
    ```bash
    pip install ultralytics easyocr opencv-python-headless
