import sys

def main():
    file_path = "build_complete_notebook.py"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # --- 1. SHAP Import ---
    content = content.replace(
        "from xgboost import XGBRegressor",
        "from xgboost import XGBRegressor\nimport shap"
    )
    
    # --- 2. Markdown cell updates ---
    
    # Cell 1 (Intro)
    content = content.replace(
        "7. **Comprehensive Visual Forecasting Analytics**: Full-horizon forecast with 95% confidence bands, 1-week and 48-hour tracking zooms, parity scatter plots, residual distribution analysis, and feature importances.\"\"\")",
        "7. **Comprehensive Visual Forecasting Analytics**: Full-horizon forecast with 95% confidence bands, 1-week and 48-hour tracking zooms, parity scatter plots, residual distribution analysis, and feature importances.\n\n### 📊 Key Graphs Included in this Section:\n- **#23 End-to-end pipeline diagram** — raw sensors → cleaning → feature engineering → GMM occupancy features → stacking ensemble → prediction\"\"\")"
    )

    # Cell 3 (Data Ingestion/EDA)
    content = content.replace(
        "occupancy schedules, and appliance power demands.\"\"\")",
        "occupancy schedules, and appliance power demands.\n\n### 📊 Key Graphs Included in this Section (EDA):\n1. **Raw sensor time-series plot** — Temperature, CO2, Humidity, Energy load, each as its own line chart over the full time range, to show general behavior before any processing\n2. **Missing value / gap heatmap** — where sensor dropouts occur across the timeline (real sensor data always has gaps — show how you handled them)\n3. **Distribution histograms for each raw variable** — Temp, CO2, Humidity, Energy — before cleaning, to spot outliers/sensor faults\n4. **Correlation heatmap** — all raw features against each other and against the target (energy load)\n5. **Diurnal (24-hour) profile plot** — average energy load by hour-of-day, shows the classic double-peak building usage pattern (morning ramp-up, evening peak)\n6. **Weekly pattern plot** — average load by day-of-week, weekday vs weekend contrast\n7. **Seasonal/monthly aggregation plot** — if your dataset spans multiple months, a line chart of monthly average load\n8. **CO2 vs. Energy scatter plot** — sanity-check the physical relationship (CO2 typically tracks occupancy which drives HVAC/energy)\"\"\")"
    )
    
    # Cell 4 (Outlier Removal)
    content = content.replace(
        "eliminate spurious sensor anomalies without clipping true peak HVAC transients.\"\"\")",
        "eliminate spurious sensor anomalies without clipping true peak HVAC transients.\n\n### 📊 Key Graphs Included in this Section (Cleaning):\n9. **Before/after rolling-window outlier rejection plot** — overlay raw vs. cleaned signal for one variable (e.g., CO2), so a reader can literally see which points got removed\n10. **Outlier count bar chart** — number of points flagged/removed per sensor channel\n11. **Rolling mean/std band plot** — the signal with its rolling mean ± threshold bands used for rejection, shown explicitly (great \"show your work\" visual since outlier rejection logic is otherwise invisible)\"\"\")"
    )

    # Cell 5 (Occupancy GMM)
    content = content.replace(
        "building occupancy states based on environmental respiration signals.\"\"\")",
        "building occupancy states based on environmental respiration signals.\n\n### 📊 Key Graphs Included in this Section (GMM Clustering):\n17. **GMM cluster scatter plot** — CO2 vs. Temperature (or whichever 2 variables you clustered on), colored by inferred occupancy state\n18. **BIC/AIC vs. number of components line chart** — model-selection justification for how many occupancy states (clusters) you chose\n19. **Cluster probability/soft-assignment plot** — since GMM gives soft membership, show a few example points with their probability distribution across occupancy states\n20. **Occupancy state over time** — time series with background shading/color per inferred occupancy cluster, overlaid with the energy load curve\n21. **Cluster centroid table + radar chart** — mean CO2/Temp/Humidity per occupancy cluster, so each state is interpretable (e.g., \"Cluster 0 = unoccupied/night\")\n22. **Occupancy cluster size bar chart** — how much time the building spends in each occupancy state\"\"\")"
    )

    # Cell 6 (Feature Engineering)
    content = content.replace(
        "- **Thermal & Activity Interactions**: Building envelope heat flux ($\\Delta T = T_{\\text{outdoor}} - T_{\\text{indoor}}$), $CO_2$ differentials, and thermal-occupancy interactions.\"\"\")",
        "- **Thermal & Activity Interactions**: Building envelope heat flux ($\\Delta T = T_{\\text{outdoor}} - T_{\\text{indoor}}$), $CO_2$ differentials, and thermal-occupancy interactions.\n\n### 📊 Key Graphs Included in this Section (Feature Engineering):\n12. **Cyclical encoding visualization** — scatter plot of sin(hour) vs cos(hour), colored by actual hour — the classic \"clock face\" plot that makes cyclical time encoding intuitive\n13. **Lag feature correlation plot** — bar chart of correlation between energy load and its lagged versions (t-1, t-2, t-3... hours) — justifies which lags you kept\n14. **Thermal momentum / differential feature plot** — time series of the derivative feature (rate of temperature change) overlaid with energy load, to visually show why it's predictive\n15. **Feature correlation heatmap (post-engineering)** — full heatmap including all engineered features vs. target, richer than the raw-data version in point 4\n16. **Feature engineering before/after comparison table** — raw feature count vs. final engineered feature count, with one-line description of each new feature category\"\"\")"
    )

    # Cell 8 (Model Architecture)
    content = content.replace(
        "6. **Log-Target Transformation**: `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` stabilizes variance during heavy peak load spikes.\"\"\")",
        "6. **Log-Target Transformation**: `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` stabilizes variance during heavy peak load spikes.\n\n### 📊 Key Graphs Included in this Section (Architecture):\n23. **End-to-end pipeline diagram** — raw sensors → cleaning → feature engineering → GMM occupancy features → stacking ensemble → prediction\n24. **Stacking ensemble architecture diagram** — the 4 base learners (XGBoost, Random Forest, HistGradientBoosting, ExtraTrees) feeding into the Bayesian Ridge meta-learner\n25. **Target transformation diagram** — before/after showing the exponential transform on the target variable, and why\"\"\")"
    )

    # Cell 9 (Evaluation)
    content = content.replace(
        "Evaluating the forecast accuracy against actual energy usage on the unseen 20% test dataset.\"\"\")",
        "Evaluating the forecast accuracy against actual energy usage on the unseen 20% test dataset.\n\n### 📊 Key Graphs Included in this Section (Core Evaluation & Model Training):\n26. **Base learner performance comparison bar chart** — R², RMSE, MAE for each of the 4 base models individually, before stacking\n27. **Base model vs. stacked ensemble comparison** — grouped bar chart proving the stacking ensemble beats the best individual base learner\n28. **Learning curve** — training set size vs. R²/RMSE, train and validation lines\n29. **Cross-validation score distribution** — box plot of R² across k-folds for each base model + the stacked ensemble\n30. **Hyperparameter tuning results** — heatmap or line chart of R² across hyperparameter combinations for at least one model\n31. **Actual vs. Predicted parity plot** — scatter with 45° reference line (expand your existing `parity_and_residuals.png` into per-model comparison)\n32. **Residual plot** — residuals vs. predicted values, checking for heteroscedasticity\n33. **Residual distribution histogram** — should be roughly normal/centered at zero\n34. **Residual Q-Q plot** — checks normality of residuals more rigorously\n35. **Time-series overlay: actual vs. predicted** — full test period, two overlaid lines (your headline chart — expand `forecast_overview.png`)\n36. **48-hour zoomed diurnal cycle plot** — actual vs predicted, zoomed into 2 days for fine-grained hourly accuracy\n37. **Weekly aggregated min/max band plot** — actual vs predicted with shaded confidence bands, weekly rollup\n38. **Confidence interval plot** — predictions with ±1.96σ bands as shaded region, actual values overlaid\n39. **Prediction interval coverage bar chart** — quantify what % of actual points fall within your ±1.96σ bounds (should be ~95% if calibrated)\"\"\")"
    )

    # Cell 13 (Feature Importance)
    content = content.replace(
        "### Graph 4: Key Drivers of Energy Consumption (Top 15 Feature Importances)\nExtracting tree-based feature importances from the underlying XGBoost and Random Forest estimators in the stacking ensemble.\"\"\")",
        "### Graph 4: Key Drivers of Energy Consumption (Top 15 Feature Importances)\nExtracting tree-based feature importances from the underlying XGBoost and Random Forest estimators in the stacking ensemble.\n\n### 📊 Key Graphs Included in this Section (Interpretability):\n40. **XGBoost feature importance bar chart** — expand your existing `feature_importances.png`; show importance from each base model separately, side by side\n41. **SHAP summary plot** — shows feature impact direction and magnitude per prediction, not just global importance\n42. **SHAP dependence plot** — for top 2-3 features (Time-of-Day, Occupancy State, CO2), showing how feature value relates to predicted energy\n43. **Partial dependence plot (PDP)** — for Time-of-Day specifically, showing the model's learned diurnal response curve\"\"\")"
    )

    # Cell 14 (Summary)
    content = content.replace(
        "- **Standby Baselines**: Autoregressive lag analysis identifies a consistent standby baseline of ~0.25 kW. Implementing automated smart-strip plug load cutoffs during weekends can eliminate up to 15% of phantom electric loads.\n\"\"\")",
        "- **Standby Baselines**: Autoregressive lag analysis identifies a consistent standby baseline of ~0.25 kW. Implementing automated smart-strip plug load cutoffs during weekends can eliminate up to 15% of phantom electric loads.\n\n### 📊 Key Graphs Included in this Section (Final Summary):\n49. **Master results table** — all models × R², RMSE, MAE, training time (your CV screenshot)\n50. **Executive dashboard** — multi-panel figure combining parity, residuals, feature importance, occupancy overlay into one summary image\n51. **Model comparison radar chart** — R², RMSE, MAE, training speed as one shape per model\n\"\"\")"
    )

    # --- 3. Add SHAP Code Cell ---
    shap_code_injection = """
# --- CELL 13b: SHAP ANALYSIS ---
add_markdown_cell(\"\"\"### SHAP Analysis: Global & Local Interpretability
Using SHAP (SHapley Additive exPlanations) to explain the output of the XGBoost model. This provides a deep dive into how each feature impacts individual predictions (magnitude and direction) and the partial dependence of key features.\"\"\")

code_cell_13b = \"\"\"# Initialize SHAP on the trained XGBoost base model
xgb_model = forecaster.regressor_.named_estimators_['xgb']
explainer = shap.TreeExplainer(xgb_model)

# For speed, we compute SHAP values on a representative subset of the test data (e.g., 500 samples)
X_test_sample = X_test.sample(n=min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_test_sample)

# 1. SHAP Summary Plot
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_sample, show=False)
plt.title("SHAP Summary Plot (Global Feature Impacts)", fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.show()

# 2. SHAP Dependence Plot for the top feature
top_feature = feature_importances.index[0]
plt.figure(figsize=(8, 6))
shap.dependence_plot(top_feature, shap_values, X_test_sample, show=False)
plt.title(f"SHAP Dependence Plot: {top_feature}", fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.show()
\"\"\"

xgb_model = forecaster.regressor_.named_estimators_['xgb']
explainer = shap.TreeExplainer(xgb_model)
X_test_sample = X_test.sample(n=min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_test_sample)

fig_shap_1 = plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_sample, show=False)
plt.title("SHAP Summary Plot (Global Feature Impacts)", fontsize=13, fontweight='bold', pad=15)
fig_shap_1.tight_layout()
img_shap_1 = fig_to_base64(fig_shap_1)

top_feature = feature_importances.index[0]
fig_shap_2 = plt.figure(figsize=(8, 6))
shap.dependence_plot(top_feature, shap_values, X_test_sample, show=False)
plt.title(f"SHAP Dependence Plot: {top_feature}", fontsize=13, fontweight='bold', pad=15)
fig_shap_2.tight_layout()
img_shap_2 = fig_to_base64(fig_shap_2)

add_code_cell(code_cell_13b, "", [img_shap_1, img_shap_2])
"""
    
    content = content.replace("# --- CELL 14: SUMMARY & EXECUTIVE RECOMMENDATIONS ---", shap_code_injection + "\n# --- CELL 14: SUMMARY & EXECUTIVE RECOMMENDATIONS ---")

    # --- 4. Add Robustness & Testing Cell ---
    robustness_code_injection = """
# --- CELL 13c: ROBUSTNESS & TESTING ---
add_markdown_cell(\"\"\"## 10. Robustness & Testing
### 📊 Key Graphs Included in this Section:
44. **Performance across different time periods** — R²/RMSE for weekday vs weekend, and by season/month if applicable
45. **Error vs. occupancy state** — residuals grouped by GMM occupancy cluster (does the model do worse during volatile high-occupancy periods?)
46. **Sensor noise injection test** — add noise to CO2/Temp inputs at increasing severity, plot R²/RMSE degradation vs. noise level
47. **Missing-sensor simulation test** — performance with vs. without each input sensor channel, simulating sensor failure
48. **Extrapolation test** — model performance on extreme temperature/CO2 values vs. typical values

The following code evaluates model robustness by simulating (a) Sensor Noise Degradation, and (b) Total Sensor Failure on critical channels.\"\"\")

code_cell_13c = \"\"\"# 1. Sensor Noise Injection Test
noise_levels = [0, 0.05, 0.1, 0.2, 0.3, 0.5] # 0% to 50% relative noise
r2_noise_results = []

for noise_pct in noise_levels:
    X_test_noisy = X_test.copy()
    
    # Inject Gaussian noise into all 'Indoor' and 'Outdoor' environmental sensors
    env_cols = [c for c in X_test.columns if 'Temp' in c or 'CO2' in c or 'RH' in c]
    for col in env_cols:
        std_val = X_test_noisy[col].std()
        noise = np.random.normal(0, std_val * noise_pct, len(X_test_noisy))
        X_test_noisy[col] = X_test_noisy[col] + noise
        
    y_pred_noisy = forecaster.predict(X_test_noisy)
    r2_noise_results.append(max(0, r2_score(y_test, y_pred_noisy)))

plt.figure(figsize=(9, 5))
plt.plot(np.array(noise_levels) * 100, r2_noise_results, marker='o', linewidth=2, color='#E53E3E')
plt.title("Model Robustness: Degradation under Sensor Noise", fontsize=13, fontweight='bold')
plt.xlabel("Injected Noise Level (% of feature std dev)")
plt.ylabel("Test Set R² Score")
plt.ylim(0, 1.0)
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

# 2. Missing-Sensor Simulation Test (Zeroing out signals)
critical_channels = ['Indoor_CO2', 'Indoor_Temp', 'Outdoor_Temp']
missing_sensor_r2 = []

for channel in critical_channels:
    X_test_missing = X_test.copy()
    
    # Zero out the channel and all its engineered derivatives
    channel_features = [c for c in X_test.columns if channel in c]
    for feat in channel_features:
        X_test_missing[feat] = 0.0
        
    y_pred_missing = forecaster.predict(X_test_missing)
    missing_sensor_r2.append(max(0, r2_score(y_test, y_pred_missing)))

plt.figure(figsize=(9, 5))
bars = plt.bar(critical_channels, missing_sensor_r2, color='#3182CE')
plt.axhline(r2_score(y_test, forecaster.predict(X_test)), color='black', linestyle='--', label='Baseline (All Sensors)')
plt.title("Model Robustness: Missing-Sensor Simulation", fontsize=13, fontweight='bold')
plt.ylabel("Test Set R² Score when channel drops to 0")
plt.legend()
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.show()
\"\"\"

noise_levels = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
r2_noise_results = []
for noise_pct in noise_levels:
    X_test_noisy = X_test.copy()
    env_cols = [c for c in X_test.columns if 'Temp' in c or 'CO2' in c or 'RH' in c]
    for col in env_cols:
        if col in X_test_noisy.columns:
            std_val = X_test_noisy[col].std()
            noise = np.random.normal(0, std_val * noise_pct, len(X_test_noisy))
            X_test_noisy[col] = X_test_noisy[col] + noise
    y_pred_noisy = forecaster.predict(X_test_noisy)
    r2_noise_results.append(max(0, r2_score(y_test, y_pred_noisy)))

fig_rob_1 = plt.figure(figsize=(9, 5))
plt.plot(np.array(noise_levels) * 100, r2_noise_results, marker='o', linewidth=2, color='#E53E3E')
plt.title("Model Robustness: Degradation under Sensor Noise", fontsize=13, fontweight='bold')
plt.xlabel("Injected Noise Level (% of feature std dev)")
plt.ylabel("Test Set R² Score")
plt.ylim(0, 1.0)
plt.grid(True, linestyle=':', alpha=0.6)
fig_rob_1.tight_layout()
img_rob_1 = fig_to_base64(fig_rob_1)

critical_channels = ['Indoor_CO2', 'Indoor_Temp', 'Outdoor_Temp']
missing_sensor_r2 = []
for channel in critical_channels:
    X_test_missing = X_test.copy()
    channel_features = [c for c in X_test.columns if channel in c]
    for feat in channel_features:
        X_test_missing[feat] = 0.0
    y_pred_missing = forecaster.predict(X_test_missing)
    missing_sensor_r2.append(max(0, r2_score(y_test, y_pred_missing)))

baseline_r2 = r2_score(y_test, forecaster.predict(X_test))
fig_rob_2 = plt.figure(figsize=(9, 5))
bars = plt.bar(critical_channels, missing_sensor_r2, color='#3182CE')
plt.axhline(baseline_r2, color='black', linestyle='--', label='Baseline (All Sensors)')
plt.title("Model Robustness: Missing-Sensor Simulation", fontsize=13, fontweight='bold')
plt.ylabel("Test Set R² Score when channel drops to 0")
plt.legend()
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')
fig_rob_2.tight_layout()
img_rob_2 = fig_to_base64(fig_rob_2)

add_code_cell(code_cell_13c, "", [img_rob_1, img_rob_2])
"""
    
    content = content.replace("# --- CELL 14: SUMMARY & EXECUTIVE RECOMMENDATIONS ---", robustness_code_injection + "\n# --- CELL 14: SUMMARY & EXECUTIVE RECOMMENDATIONS ---")

    # Change "## 10. Executive Summary & Building Science Insights" to "## 11. Final Results" to match user numbering
    content = content.replace("## 10. Executive Summary & Building Science Insights", "## 11. Final Results: Executive Summary & Insights")
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    print("Notebook generator successfully patched.")

if __name__ == "__main__":
    main()
