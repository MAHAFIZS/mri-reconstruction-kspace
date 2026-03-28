# MRI Reconstruction from Undersampled k-Space

## Overview
This project presents a Python-based MRI reconstruction pipeline that simulates accelerated MRI acquisition using undersampled k-space and reconstructs images using inverse Fourier methods.

The implementation demonstrates core MRI concepts including k-space representation, Cartesian undersampling, zero-filled reconstruction, and quantitative evaluation of reconstruction quality.

---

## Motivation
A major challenge in MRI is balancing image quality and acquisition time. Faster acquisition can be achieved by undersampling k-space, but this often introduces reconstruction artifacts and loss of detail.

This project explores that tradeoff through a simplified reconstruction pipeline inspired by accelerated MRI methods.

---

## Key Contributions
- Simulated MRI acquisition in the Fourier domain
- Implemented Cartesian undersampling masks for k-space reduction
- Reconstructed images from undersampled k-space using inverse FFT
- Visualized full and undersampled k-space representations
- Quantified reconstruction quality using MSE and PSNR

---

## Methodology

### 1. Phantom Generation
A Shepp-Logan phantom is used as a standard synthetic image for MRI-style reconstruction experiments.

### 2. k-Space Transformation
The image is transformed into k-space using a centered 2D Fourier transform.

### 3. Undersampling
A Cartesian undersampling mask is applied to simulate accelerated MRI acquisition while preserving low-frequency center information.

### 4. Reconstruction
The undersampled k-space is reconstructed using inverse Fourier transform.

### 5. Quantitative Evaluation
Reconstruction quality is evaluated using:
- Mean Squared Error (MSE)
- Peak Signal-to-Noise Ratio (PSNR)

---

## Features
- Centered 2D FFT and inverse FFT
- Cartesian undersampling mask generation
- Full vs undersampled reconstruction comparison
- Error map visualization
- Quantitative reconstruction metrics

---

## Project Structure
```text
mri-reconstruction-kspace/
├── output/
├── src/
│   └── mri_reconstruction.py
├── requirements.txt
└── README.md


Installation
pip install -r requirements.txt
Usage
python src/mri_reconstruction.py
Example Output

The script generates:

reconstruction summary figure
undersampled k-space visualization
terminal metrics (MSE and PSNR)

Example result:

MSE: 0.008553
PSNR: 20.68 dB
Research Context

This project addresses a core MRI reconstruction problem: recovering image quality from reduced acquisition data. It is relevant to accelerated MRI, inverse problems in medical imaging, and physics-informed reconstruction pipelines.

Future Work
Variable-density undersampling
Reconstruction from real MRI slices
Comparison of multiple undersampling factors
Regularized or compressed-sensing-based reconstruction
Learning-based MRI reconstruction approaches
Author

M A Hafiz
Medical Engineering | MRI & Biomedical Imaging

