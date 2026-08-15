# WindGCN-Net: Dynamic Wind-Aware Spatial Graph Neural Network for Multi-Node Air Quality Forecasting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Publication-Ready Framework**: A physics-informed deep learning architecture combining **Variational Mode Decomposition (VMD)** noise filtering with a **Dynamic Wind-Aware Graph Convolutional Network (WindGCN-GRU)** for multi-horizon air quality forecasting across IoT monitoring networks.

---

## 🌟 Overview & Key Contributions

Standard Graph Convolutional Networks (GCNs) assume static geographic adjacency matrices based purely on Euclidean distance $d_{ij}$. However, atmospheric pollutant dispersion is **anisotropic and highly dynamic**, dictated by real-time wind speed and wind direction vectors $\phi(t)$. 

**WindGCN-Net** bridges signal processing and physics-informed graph neural networks through three main contributions:
1. **Signal Denoising via VMD**: Decomposes noisy IoT pollutant time-series into 4 Intrinsic Mode Functions (IMFs), removing high-frequency hardware noise ($\text{IMF}_4$) while preserving long-term baseline trends and traffic dispersion patterns.
2. **Dynamic Wind-Aware Adjacency $A_{ij}(t)$**: Dynamically computes dynamic hourly spatial coupling strength based on directional wind alignment $\max(0, \cos(\theta_{ij} - \phi(t)))$ and spatial decay $\exp(-d_{ij}^2/\sigma^2)$.
3. **Multi-Horizon Spatiotemporal Forecasting**: Combines spatial graph convolutions (`WindGCNLayer`) with a 2-Layer GRU sequence model to accurately predict $\text{PM}_{2.5}$ levels for 6-hour, 12-hour, and 24-hour ahead horizons across 5 nodes in Chennai, India.

---

## 🏗️ Model Architecture

$$\begin{aligned}
\text{Dynamic Adjacency:} \quad & A_{ij}(t) = \exp\left(-\frac{d_{ij}^2}{\sigma^2}\right) \cdot \max(0, \cos(\theta_{ij} - \phi(t))) \\
\text{Spatial Graph Conv:} \quad & H^{(t)} = \sigma\left( \tilde{D}^{-\frac{1}{2}} \tilde{A}^{(t)} \tilde{D}^{-\frac{1}{2}} X^{(t)} W + b \right)
\end{aligned}$$

![Model Architecture](model_architecture_diagram.png)

---

## 📊 Key Results & Performance

Evaluated on a held-out test set spanning May 2026 – August 2026 (2,295 timesteps):

| Horizon | Node Name | RMSE ($\mu g/m^3$) | MAE ($\mu g/m^3$) | $R^2$ Score | MAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **6-Hour** | **N1_Manali** | **2.68** | **2.13** | **0.836** | **12.55%** |
| **6-Hour** | **N2_Nungambakkam** | **2.74** | **2.17** | **0.828** | **12.50%** |
| **12-Hour** | **N1_Manali** | **4.11** | **3.26** | **0.608** | **18.65%** |
| **24-Hour** | **N1_Manali** | **4.55** | **3.62** | **0.512** | **21.45%** |

---

## 📁 Repository Structure

```text
├── Dataset/
│   ├── fetch_chennai_airquality.py   # Multi-node Open-Meteo data fetcher
│   ├── chennai_air_quality_cleaned.csv# VMD-denoised multi-node dataset (114,960 rows)
│   ├── chennai_graph_dataset.pt      # PyTorch sliding window dataset tensors (X, Y, A)
│   └── evaluation_metrics.csv        # Comprehensive multi-horizon performance metrics
├── vmd.py                            # Variational Mode Decomposition signal processing pipeline
├── spatial_graph.py                  # Dynamic wind-aware adjacency matrix generator
├── model_windgcn.py                  # PyTorch WindGCN-GRU model definition & training loop
├── evaluate_model.py                 # Multi-horizon test set evaluation & metric calculation
├── vmd_decomposition.png             # Figure 1: VMD noise filtering verification
├── spatial_nodes_map.png             # Figure 2: Chennai IoT node geographic layout map
├── wind_adjacency_matrix.png         # Figure 3: Dynamic wind adjacency heatmaps
├── model_architecture_diagram.png    # Figure 4: WindGCN-GRU neural network schematic
├── training_loss_curve.png           # Figure 5: Training vs Validation loss curve
├── forecast_eval_curves.png          # Figure 6: Multi-horizon ground truth vs forecast curves
├── metrics_comparison_bar.png        # Figure 7: Spatial node metric bar chart comparisons
└── README.md                         # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Installation
```bash
git clone https://github.com/your-username/WindGCN-Net.git
cd WindGCN-Net
python -m venv .env
source .env/bin/activate
pip install -r requirements.txt
```

### 2. Signal Denoising (VMD)
```bash
python vmd.py
```

### 3. Build Dynamic Spatial Graph Tensors
```bash
python spatial_graph.py
```

### 4. Train WindGCN-GRU Model
```bash
python model_windgcn.py
```

### 5. Evaluate Multi-Horizon Forecasts
```bash
python evaluate_model.py
```

---

## 📜 Citation & Research Paper

If you use this repository or framework in your research, please cite:

```bibtex
@article{windgcn2026,
  title={Physics-Informed Multi-Node Spatiotemporal Air Quality Forecasting via Variational Mode Decomposition and Dynamic Wind-Aware Graph Neural Networks},
  author={Your Name and Collaborators},
  journal={IEEE Transactions on Environmental Data Engineering / Air Quality Research},
  year={2026}
}
```

---
*Developed for advanced spatiotemporal air quality prediction research.*
