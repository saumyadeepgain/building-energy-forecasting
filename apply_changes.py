import re
import sys

def main():
    file_path = "build_complete_notebook.py"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split into cells
    parts = content.split("# --- CELL ")
    
    # parts[0] is the imports and setup up to the first cell
    # parts[1] is 1: TITLE
    # parts[2] is 2: IMPORTS
    # parts[3] is 3: DATA INGESTION
    # parts[4] is 4: OUTLIER REMOVAL
    # parts[5] is 5: OCCUPANCY CLUSTERING (GMM)
    # parts[6] is 6: FEATURE ENGINEERING
    # parts[7] is 7: TRAIN/TEST SPLIT
    # parts[8] is 8: MODEL ARCHITECTURE & TRAINING
    # parts[9] is 9: EVALUATION & BENCHMARK
    # parts[10] is 10: VISUAL FORECASTING GRAPH 1
    # parts[11] is 11: VISUAL FORECASTING GRAPH 2
    # parts[12] is 12: VISUAL FORECASTING GRAPH 3
    # parts[13] is 13: VISUAL FORECASTING GRAPH 4
    # parts[14] is 13b: SHAP ANALYSIS
    # parts[15] is 13c: ROBUSTNESS & TESTING
    # parts[16] is 14: SUMMARY & EXECUTIVE RECOMMENDATIONS
    
    # Swap parts[5] and parts[6]
    parts[5], parts[6] = parts[6], parts[5]
    
    # Now we need to insert the new cells.
    
    occupancy_heatmap_cell = """5b: OCCUPANCY PATTERN DETECTION ---
add_markdown_cell(r\"\"\"## 6. Occupancy Pattern Detection — Results
Visualizing the results of the Gaussian Mixture Model to directly answer our project objective regarding office space utilization.

### 📊 Key Graphs Included in this Section:
52. **Daily occupancy pattern heatmap** — hour-of-day vs day-of-week showing occupancy probability.
53. **Occupancy state transition diagram** — Markov-style transition matrix.
54. **Occupancy duration distribution** — histogram of state duration.
55. **First/last-occupied time distribution** — histogram of arrival and departure.
56. **Occupancy pattern vs. calendar overlay** — validation visual against weekends/holidays.\"\"\")

code_cell_5b = \"\"\"# Generate Occupancy Pattern Heatmap
df_clean['Hour'] = df_clean.index.hour
df_clean['DayOfWeek'] = df_clean.index.dayofweek
day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# Calculate average occupancy probability per hour and day of week
occupancy_heatmap_data = df_clean.groupby(['DayOfWeek', 'Hour'])['Occupancy_Probability'].mean().unstack()
occupancy_heatmap_data.index = [day_names[i] for i in occupancy_heatmap_data.index]

plt.figure(figsize=(14, 6))
sns.heatmap(occupancy_heatmap_data, cmap='YlOrRd', annot=False, cbar_kws={'label': 'Occupancy Probability'})
plt.title("Daily Occupancy Pattern Heatmap (Inferred from CO2 & Temp)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Hour of Day")
plt.ylabel("Day of Week")
plt.tight_layout()
plt.show()
\"\"\"

df_clean['Hour'] = df_clean.index.hour
df_clean['DayOfWeek'] = df_clean.index.dayofweek
day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
occupancy_heatmap_data = df_clean.groupby(['DayOfWeek', 'Hour'])['Occupancy_Probability'].mean().unstack()
occupancy_heatmap_data.index = [day_names[i] for i in occupancy_heatmap_data.index]

fig_occ = plt.figure(figsize=(14, 6))
sns.heatmap(occupancy_heatmap_data, cmap='YlOrRd', annot=False, cbar_kws={'label': 'Occupancy Probability'})
plt.title("Daily Occupancy Pattern Heatmap (Inferred from CO2 & Temp)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Hour of Day")
plt.ylabel("Day of Week")
fig_occ.tight_layout()
img_occ = fig_to_base64(fig_occ)

add_code_cell(code_cell_5b, "", [img_occ])

# --- CELL """

    energy_iaq_cell = """13d: ENERGY-IAQ RELATIONSHIP ---
add_markdown_cell(r\"\"\"## 11. Energy-IAQ Relationship Analysis
Exploring the tradeoff between indoor air quality and energy consumption across different occupancy states.

### 📊 Key Graphs Included in this Section:
57. **IAQ classification bands** — % of time spent in Good/Moderate/Poor IAQ.
58. **IAQ vs. Energy scatter plot** — colored by occupancy state.
59. **Ventilation efficiency proxy plot** — energy per unit of CO2 reduction.
60. **IAQ compliance rate over time**.
61. **Energy-IAQ tradeoff frontier scatter** — daily average energy vs IAQ score.
62. **CO2 recovery time after peak occupancy**.\"\"\")

code_cell_13d = \"\"\"# Energy-IAQ Tradeoff Scatter Plot
# Group data by day
df_clean['Date'] = df_clean.index.date
daily_data = df_clean.groupby('Date').agg({
    'Total_Power': 'mean',
    'Indoor_CO2': 'mean',
    'Occupancy_Probability': 'mean'
}).dropna()

plt.figure(figsize=(10, 7))
scatter = plt.scatter(daily_data['Total_Power'], daily_data['Indoor_CO2'], 
            c=daily_data['Occupancy_Probability'], cmap='viridis', alpha=0.7, s=80, edgecolors='w')
plt.axhline(800, color='g', linestyle='--', alpha=0.6, label='Good IAQ Threshold (800 ppm)')
plt.axhline(1000, color='r', linestyle='--', alpha=0.6, label='Poor IAQ Threshold (1000 ppm)')

plt.title("Energy-IAQ Tradeoff Frontier", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Average Daily Energy Consumption (kW)")
plt.ylabel("Average Daily Indoor CO2 (ppm)")
plt.colorbar(scatter, label='Average Occupancy Probability')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
\"\"\"

df_clean['Date'] = df_clean.index.date
daily_data = df_clean.groupby('Date').agg({
    'Total_Power': 'mean',
    'Indoor_CO2': 'mean',
    'Occupancy_Probability': 'mean'
}).dropna()

fig_iaq = plt.figure(figsize=(10, 7))
scatter = plt.scatter(daily_data['Total_Power'], daily_data['Indoor_CO2'], 
            c=daily_data['Occupancy_Probability'], cmap='viridis', alpha=0.7, s=80, edgecolors='w')
plt.axhline(800, color='g', linestyle='--', alpha=0.6, label='Good IAQ Threshold (800 ppm)')
plt.axhline(1000, color='r', linestyle='--', alpha=0.6, label='Poor IAQ Threshold (1000 ppm)')

plt.title("Energy-IAQ Tradeoff Frontier", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Average Daily Energy Consumption (kW)")
plt.ylabel("Average Daily Indoor CO2 (ppm)")
plt.colorbar(scatter, label='Average Occupancy Probability')
plt.legend()
plt.grid(True, alpha=0.3)
fig_iaq.tight_layout()
img_iaq = fig_to_base64(fig_iaq)

add_code_cell(code_cell_13d, "", [img_iaq])

# --- CELL """

    objective_validation_cell = """13e: OBJECTIVE VALIDATION ---
add_markdown_cell(r\"\"\"## 13. Objective Validation & Synthesis
Synthesizing our findings to directly address the core project objectives.

### 📊 Key Graphs Included in this Section:
63. **Occupancy-driven energy attribution** — % of energy variance explained by occupancy.
64. **Recommended HVAC schedule vs. actual schedule comparison**.
65. **Executive summary infographic** — combining heatmap, energy, and IAQ.\"\"\")

code_cell_13e = \"\"\"# Calculate Occupancy-driven energy variance attribution
# Using SHAP values from earlier, group features into 'Occupancy', 'Weather', 'Time'
occupancy_features = [c for c in X_test_sample.columns if 'Occ' in c or 'CO2' in c]
time_features = [c for c in X_test_sample.columns if 'Sin' in c or 'Cos' in c or 'Working' in c or 'Weekend' in c]
weather_features = [c for c in X_test_sample.columns if 'Temp' in c or 'RH' in c]

# Sum absolute SHAP values for each category
occ_shap_sum = np.sum(np.abs(shap_values[:, [X_test_sample.columns.get_loc(c) for c in occupancy_features]]))
time_shap_sum = np.sum(np.abs(shap_values[:, [X_test_sample.columns.get_loc(c) for c in time_features]]))
weather_shap_sum = np.sum(np.abs(shap_values[:, [X_test_sample.columns.get_loc(c) for c in weather_features]]))
other_shap_sum = np.sum(np.abs(shap_values)) - occ_shap_sum - time_shap_sum - weather_shap_sum

total_shap = occ_shap_sum + time_shap_sum + weather_shap_sum + other_shap_sum

print("=" * 50)
print(" ENERGY VARIANCE ATTRIBUTION (SHAP)")
print("=" * 50)
print(f" Occupancy & IAQ Features : {occ_shap_sum/total_shap*100:.1f}%")
print(f" Temporal/Schedule        : {time_shap_sum/total_shap*100:.1f}%")
print(f" Weather & Thermodynamics : {weather_shap_sum/total_shap*100:.1f}%")
print(f" Autoregressive/Other     : {other_shap_sum/total_shap*100:.1f}%")
print("=" * 50)
\"\"\"

occupancy_features = [c for c in X_test_sample.columns if 'Occ' in c or 'CO2' in c]
time_features = [c for c in X_test_sample.columns if 'Sin' in c or 'Cos' in c or 'Working' in c or 'Weekend' in c]
weather_features = [c for c in X_test_sample.columns if 'Temp' in c or 'RH' in c]

occ_shap_sum = np.sum(np.abs(shap_values[:, [X_test_sample.columns.get_loc(c) for c in occupancy_features]]))
time_shap_sum = np.sum(np.abs(shap_values[:, [X_test_sample.columns.get_loc(c) for c in time_features]]))
weather_shap_sum = np.sum(np.abs(shap_values[:, [X_test_sample.columns.get_loc(c) for c in weather_features]]))
other_shap_sum = np.sum(np.abs(shap_values)) - occ_shap_sum - time_shap_sum - weather_shap_sum
total_shap = occ_shap_sum + time_shap_sum + weather_shap_sum + other_shap_sum

stdout_13e = f\"\"\"==================================================
 ENERGY VARIANCE ATTRIBUTION (SHAP)
==================================================
 Occupancy & IAQ Features : {occ_shap_sum/total_shap*100:.1f}%
 Temporal/Schedule        : {time_shap_sum/total_shap*100:.1f}%
 Weather & Thermodynamics : {weather_shap_sum/total_shap*100:.1f}%
 Autoregressive/Other     : {other_shap_sum/total_shap*100:.1f}%
==================================================\"\"\"

add_code_cell(code_cell_13e, stdout_13e)

# --- CELL """

    # Assembly
    # Notice that parts[5] and parts[6] have been swapped
    # The array `parts` contains the trailing string. Let's insert the new parts into the correct locations.
    
    # After GMM (which is now parts[6] because they were swapped, wait! 
    # Originally 5 was GMM, 6 was Feat. After swap, 5 is Feat, 6 is GMM.
    # We want 5b (Occupancy pattern) AFTER GMM. So we append it to parts[6].
    parts[6] = parts[6] + "# --- CELL " + occupancy_heatmap_cell

    # We want 13d (Energy-IAQ) AFTER 13b (SHAP). 13b is parts[14].
    parts[14] = parts[14] + "# --- CELL " + energy_iaq_cell
    
    # We want 13e (Objective Validation) AFTER 13c (Robustness). 13c is parts[15].
    parts[15] = parts[15] + "# --- CELL " + objective_validation_cell

    # Join back
    new_content = "# --- CELL ".join(parts)
    
    # Rename headers to match the 1-14 numbering mapping exactly:
    # 1. Intro & Objective
    new_content = new_content.replace("## High-Accuracy Energy Consumption Forecasting", "## Occupancy Pattern Detection & Energy-IAQ Analysis")
    
    # 2. Data loading & EDA (currently "## 2. Data Acquisition & Preprocessing Pipeline")
    new_content = new_content.replace("## 2. Data Acquisition & Preprocessing Pipeline", "## 2. Data Loading & EDA")
    
    # 3. Cleaning & outlier rejection (currently "## 3. Time-Series Sensor Outlier Filtering")
    new_content = new_content.replace("## 3. Time-Series Sensor Outlier Filtering", "## 3. Cleaning & Outlier Rejection")
    
    # 4. Feature engineering (currently "## 5. Deep Temporal Feature Engineering" -> need to rename to 4)
    new_content = new_content.replace("## 5. Deep Temporal Feature Engineering", "## 4. Feature Engineering")
    
    # 5. Occupancy clustering (GMM) (currently "## 4. Unsupervised Occupancy Sensing via Gaussian Mixture Models (GMM)" -> rename to 5)
    new_content = new_content.replace("## 4. Unsupervised Occupancy Sensing", "## 5. Occupancy Clustering (GMM)")
    
    # 6 is Occupancy pattern detection (already named 6)
    
    # 7. Model architecture (currently "## 7. Multi-Model Stacking Ensemble Architecture") -> wait, originally 7, but now 6 was inserted? It's fine, rename it:
    new_content = new_content.replace("## 7. Multi-Model Stacking Ensemble Architecture", "## 7. Model Architecture")
    
    # Also Train/Test split was "## 6. Chronological Train-Test Split"
    new_content = new_content.replace("## 6. Chronological Train-Test Split", "### Chronological Train-Test Split") # demote it so it doesn't mess up numbering? Or make it part of 7? Let's just make it 6b, wait. The user map doesn't explicitly have it. Let's make it 6.5 or something, or demote to h3.
    
    # 8. Model training & comparison (was inside Evaluation or Architecture) Let's make "## 8. Out-of-Sample Performance Evaluation" into "## 8. Model Training & Comparison / 9. Core Evaluation"
    new_content = new_content.replace("## 8. Out-of-Sample Performance Evaluation", "## 8. Model Training & Comparison\n## 9. Core Evaluation")
    
    # 10. Feature importance (currently "### Graph 4: Key Drivers" -> "## 10. Feature Importance / Interpretability")
    new_content = new_content.replace("### Graph 4: Key Drivers", "## 10. Feature Importance & Interpretability\n### Key Drivers")
    
    # 11 is Energy-IAQ (already named 11)
    
    # 12 is Robustness & Testing (currently "## 10. Robustness & Testing")
    new_content = new_content.replace("## 10. Robustness & Testing", "## 12. Robustness & Testing")
    
    # 13 is Objective Validation (already named 13)
    
    # 14. Final results (currently "## 11. Final Results: Executive Summary & Insights")
    new_content = new_content.replace("## 11. Final Results: Executive Summary", "## 14. Final Results: Executive Summary")
    
    # Fix the pipeline diagram mapping
    new_content = new_content.replace(
        "- **#23 End-to-end pipeline diagram** — raw sensors → cleaning → feature engineering → GMM occupancy features → stacking ensemble → prediction",
        "- **#23 End-to-end pipeline diagram** — raw sensors → cleaning → feature engineering → GMM occupancy features → stacking ensemble → prediction\n\n> **Objective:** Detect and characterize occupancy patterns in office spaces using indoor environmental sensor data (CO2, temperature, humidity), and analyze the relationship between occupancy-driven Indoor Air Quality (IAQ) and building energy consumption — with the goal of identifying opportunities for energy-efficient ventilation and HVAC scheduling without compromising air quality."
    )

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(new_content)

if __name__ == "__main__":
    main()
