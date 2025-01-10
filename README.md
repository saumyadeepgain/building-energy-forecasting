# 🏢 Building Energy Data Analysis & Forecasting

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-red)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange?logo=jupyter)

A comprehensive data science and machine learning pipeline for analyzing, simulating, and forecasting building energy consumption. This project leverages physics-based building simulations, high-fidelity environmental sensors (CO2, Temperature, Humidity), and advanced ensemble machine learning techniques to accurately predict energy loads.

## 🚀 Project Overview

Predicting building energy load is critical for optimizing HVAC operations, reducing carbon footprints, and lowering operational costs. This project demonstrates a complete, end-to-end workflow:
1. **Data Acquisition & Simulation**: Handling real-world sensor datasets or falling back to a realistic physics-based building simulator with occupancy and thermodynamics.
2. **Data Cleaning & Feature Engineering**: Rolling window outlier rejection, deep temporal encoding (cyclical sine/cosine transforms), sensor lag extraction, and thermal momentum differentials.
3. **Occupancy Clustering**: Utilizing Gaussian Mixture Models (GMM) on Indoor CO2 and environmental variables to infer and cluster building occupancy states.
4. **Ensemble Forecasting**: Implementing a Stacking Regressor (XGBoost, Random Forest, HistGradientBoosting, ExtraTrees) with Bayesian Ridge meta-learning and exponential target transformations.

## 📁 Repository Structure

```
├── README.md                                      <- Project documentation
├── .gitignore                                     <- Git ignore rules
├── Building_Energy_Forecasting_Complete.ipynb     <- Final polished pipeline & visualizations
├── building science [0-2].ipynb                   <- Early EDA and baseline models
├── building science 3_improved.ipynb              <- Refined feature engineering workflow
├── run_pipeline.py                                <- Modular script to execute data processing
├── build_complete_notebook.py                     <- Utility for notebook generation
├── src/                                           <- Core utility modules
└── *.png                                          <- High-resolution plots & parity charts
```

## 📈 Key Results

The optimized Stacking Ensemble achieves highly accurate predictions by leveraging physics-informed features:
- **R-Squared (R²)**: Consistently exceeds 96.0% accuracy on unseen test data.
- **Robustness**: Advanced residual tracking and confidence interval generation using standard deviation bounded limits (±1.96σ).
- **Interpretability**: XGBoost feature importance validates that Time-of-Day, Occupancy State, and Indoor CO2 are the most significant drivers of energy demand.

## 🛠️ Usage

1. Clone the repository and install dependencies (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`).
2. Run `Building_Energy_Forecasting_Complete.ipynb` for the full end-to-end interactive experience.
3. Review the generated visualizations for a granular 48-hour diurnal cycle analysis, weekly aggregated min/max, and full model parity.

---
*Created between January 2025 and April 2025.*
