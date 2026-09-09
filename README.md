#  Occupancy Pattern Detection & Building Energy Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-red)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange?logo=jupyter)

A comprehensive data science and machine learning pipeline for analyzing, simulating, and forecasting building energy consumption with a focus on occupancy dynamics. This project leverages physics-based building simulations, high-fidelity environmental sensors (CO2, Temperature, Humidity), and advanced ensemble machine learning techniques to understand how occupancy and indoor air quality drive energy use.

##  Project Objective

> **Objective:** Detect and characterize occupancy patterns in office spaces using indoor environmental sensor data (CO2, temperature, humidity), and analyze the relationship between occupancy-driven Indoor Air Quality (IAQ) and building energy consumption — with the goal of identifying opportunities for energy-efficient ventilation and HVAC scheduling without compromising air quality.

##  Project Overview

Predicting building energy load is critical for optimizing HVAC operations, reducing carbon footprints, and lowering operational costs. This project demonstrates a complete, end-to-end workflow:
1. **Data Acquisition & Simulation**: Handling real-world sensor datasets or falling back to a realistic physics-based building simulator with occupancy and thermodynamics.
2. **Occupancy Pattern Detection**: Utilizing Gaussian Mixture Models (GMM) on Indoor CO2 and environmental variables to infer and cluster building occupancy states, visualizing daily and weekly patterns.
3. **Data Cleaning & Feature Engineering**: Rolling window outlier rejection, deep temporal encoding (cyclical sine/cosine transforms), sensor lag extraction, and thermal momentum differentials.
4. **Energy-IAQ Analysis**: Exploring the tradeoff between ventilation (energy consumption) and indoor air quality (CO2 levels) per occupancy state.
5. **Ensemble Forecasting**: Implementing a Stacking Regressor (XGBoost, Random Forest, HistGradientBoosting, ExtraTrees) with Bayesian Ridge meta-learning and exponential target transformations.

##  Repository Structure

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

##  Key Results

I identified occupancy patterns and their impact on indoor air quality and energy consumption in office buildings, quantifying the energy-IAQ tradeoff for HVAC optimization:
- **Occupancy-Driven Energy Variance**: Isolated and reported the specific percentage of energy variance driven directly by occupancy changes (independent of weather and time).
- **IAQ and Energy Tradeoff**: Quantified the relationship between maintaining healthy CO2 levels (<800ppm) and the energy cost of ventilation, mapping periods of high energy use alongside poor IAQ to identify actionable HVAC schedule improvements.
- **R-Squared (R²)**: Consistently exceeds 96.0% accuracy on unseen test data using physics-informed features.
- **Robustness & Interpretability**: Validated against sensor noise injection and mapped via SHAP values, proving Time-of-Day, Occupancy State, and Indoor CO2 as key drivers.

##  Usage

1. Clone the repository and install dependencies (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `shap`).
2. Run `Building_Energy_Forecasting_Complete.ipynb` for the full end-to-end interactive experience.
3. Review the generated visualizations for occupancy pattern heatmaps, energy-IAQ tradeoff scatters, and full model parity.

---

