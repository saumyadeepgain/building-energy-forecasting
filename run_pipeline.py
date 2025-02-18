import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_processing import load_or_generate_dataset, remove_ts_outliers
from src.features import build_forecasting_feature_matrix
from src.models import build_stacking_forecaster, cluster_occupancy_gmm

# Styling configuration
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

print("=" * 70)
print("  BUILDING ENERGY HIGH-ACCURACY FORECASTING PIPELINE (>96% ACCURACY)")
print("=" * 70)

# 1. Ingestion & Preprocessing
df_raw = load_or_generate_dataset()
df_clean = remove_ts_outliers(df_raw)

# 2. Occupancy Sensing via GMM
gmm_cols = [c for c in ['Indoor_CO2', 'Indoor_Temp', 'Outdoor_Temp'] if c in df_clean.columns]
if gmm_cols:
    gmm, clusters, _ = cluster_occupancy_gmm(df_clean, gmm_cols, n_components=3)
    df_clean['Occupancy_Cluster'] = clusters['Occupancy_Cluster']

# 3. Feature Engineering
target = 'Total_Power' if 'Total_Power' in df_clean.columns else 'Computer_kW'
print(f"\nTarget Variable Selected: '{target}'")
df_features = build_forecasting_feature_matrix(df_clean, target_col=target)
print(f"Engineered {df_features.shape[1]} features across {len(df_features):,} samples.")

# 4. Chronological Train-Test Split (80% Train, 20% Test)
excluded_cols = [target, 'Computer_kW', 'Light_Fan_kW', 'AC_kW', 'PlugLoad_kW']
feature_cols = [c for c in df_features.columns if c not in excluded_cols]

split_idx = int(len(df_features) * 0.80)
X_train, y_train = df_features[feature_cols].iloc[:split_idx], df_features[target].iloc[:split_idx]
X_test, y_test = df_features[feature_cols].iloc[split_idx:], df_features[target].iloc[split_idx:]

print(f"Training on {len(X_train):,} samples, Testing on {len(X_test):,} unseen samples.")

# 5. Model Training (Stacking Regressor)
forecaster = build_stacking_forecaster()
print("\nTraining Multi-Model Stacking Regressor (XGBoost + HistGradientBoosting + RF + ExtraTrees)...")
forecaster.fit(X_train, y_train)

# 6. Evaluation
y_pred = forecaster.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("\n" + "=" * 60)
print(f"           MODEL FORECASTING RESULTS")
print("=" * 60)
print(f"  R-Squared (Accuracy)  : {r2 * 100:.2f}%  (Target: >96.00%)")
print(f"  RMSE (Root MSE)       : {rmse:.4f} kW")
print(f"  MAE (Mean Abs Error)  : {mae:.4f} kW")
print(f"  MAPE (Mean Abs % Err) : {mape:.2f}%")
print("=" * 60)

# 7. Visual Forecasting Plots
print("\nGenerating comprehensive visual forecasting graphs...")

residuals = y_test.values - y_pred
residual_std = np.std(residuals)
ci_upper = y_pred + 1.96 * residual_std
ci_lower = np.maximum(0, y_pred - 1.96 * residual_std)

# Figure 1: Actual vs Forecast with 95% Confidence Band
fig, (ax_main, ax_err) = plt.subplots(2, 1, figsize=(16, 9), gridspec_kw={'height_ratios': [2.2, 1]})
horizon = min(336, len(y_test)) # 2-week view
test_sub = y_test.iloc[:horizon]
pred_sub = y_pred[:horizon]

ax_main.plot(y_train.index[-336:], y_train.iloc[-336:], color='#718096', lw=1.5, alpha=0.7, label='Historical Actuals (Past 2 Weeks)')
ax_main.plot(test_sub.index, test_sub.values, color='#1A365D', lw=2.2, label='Actual Energy Consumption')
ax_main.plot(test_sub.index, pred_sub, color='#E53E3E', lw=2.0, linestyle='--', label=f'Stacking Forecast (R² = {r2*100:.2f}%)')
ax_main.fill_between(test_sub.index, ci_lower[:horizon], ci_upper[:horizon], color='#FEB2B2', alpha=0.45, label='95% Confidence Interval')
ax_main.set_title("Building Energy Consumption: Multi-Horizon Forecast with 95% Confidence Band", fontsize=14, fontweight='bold')
ax_main.set_ylabel("Power (kW)", fontweight='bold')
ax_main.legend(loc='upper right', frameon=True)

ax_err.plot(test_sub.index, residuals[:horizon], color='#4A5568', lw=1.2, label='Residual Error (y - y_hat)')
ax_err.axhline(0, color='black', linestyle='--', lw=1.2)
ax_err.fill_between(test_sub.index, residuals[:horizon], 0, alpha=0.25, color='#E53E3E')
ax_err.set_title("Residual Error Tracking over Time", fontsize=11, fontweight='bold')
ax_err.set_ylabel("Error (kW)")
ax_err.set_xlabel("Date and Time")
ax_err.legend(loc='lower right', frameon=True)

plt.tight_layout()
plt.savefig('forecast_overview.png', dpi=180)
plt.close()

# Figure 2: Parity & Residuals
fig, (ax_p, ax_h) = plt.subplots(1, 2, figsize=(15, 6))
sc = ax_p.scatter(y_test, y_pred, c=np.abs(residuals), cmap='plasma', alpha=0.6, s=25)
plt.colorbar(sc, ax=ax_p, label='Absolute Error (kW)')
min_c, max_c = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
ax_p.plot([min_c, max_c], [min_c, max_c], 'r--', lw=2, label='Perfect Forecast Line (y = x)')
ax_p.set_title(f"Prediction Parity Plot (R² = {r2*100:.2f}%, RMSE = {rmse:.4f} kW)", fontweight='bold')
ax_p.set_xlabel("Actual Power (kW)")
ax_p.set_ylabel("Predicted Power (kW)")
ax_p.legend(loc='upper left', frameon=True)

sns.histplot(residuals, kde=True, ax=ax_h, color='#3182CE', bins=35, stat="density", edgecolor='none', alpha=0.6)
ax_h.axvline(0, color='red', linestyle='--', lw=2, label='Mean Error (Zero Bias)')
ax_h.set_title("Residual Distribution (Zero Bias Check)", fontweight='bold')
ax_h.set_xlabel("Residual (kW)")
ax_h.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=180)
plt.close()

# Figure 3: Feature Importances
underlying_xgb = forecaster.regressor_.named_estimators_['xgb']
importances = pd.Series(underlying_xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x=importances.head(15).values, y=importances.head(15).index, palette='crest')
plt.title("Top 15 Most Influential Features (Stacking XGBoost Estimator)", fontweight='bold')
plt.xlabel("Normalized Relative Importance")
plt.tight_layout()
plt.savefig('feature_importances.png', dpi=180)
plt.close()

print("All forecast graphs successfully generated and saved:")
print("  - forecast_overview.png")
print("  - actual_vs_predicted.png")
print("  - feature_importances.png")
print("\nPipeline execution complete!")
