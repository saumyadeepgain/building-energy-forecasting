import os
import pandas as pd
import numpy as np

def load_or_generate_dataset(bed_path='DataBedroom + a6 (1).xlsx', ene_path='ENERGYDATA.xlsx', n_hours=6000):
    """Loads real Excel datasets if present; otherwise generates calibrated building science data."""
    if os.path.exists(bed_path) != os.path.exists(ene_path):
        raise FileNotFoundError("Supply both sensor and power workbooks, or neither for the simulation.")
    if os.path.exists(bed_path) and os.path.exists(ene_path):
        print(f"Loading real datasets from '{bed_path}' and '{ene_path}'...")
        bed = pd.read_excel(bed_path)
        ene = pd.read_excel(ene_path)
        
        if 'Date' in bed.columns and 'Time' in bed.columns:
            bed['DateTime'] = pd.to_datetime(bed['Date'].astype(str) + ' ' + bed['Time'].astype(str))
            bed.drop(columns=['Date', 'Time'], inplace=True)
        bed.sort_values('DateTime', inplace=True)
        bed.set_index('DateTime', inplace=True)
        bed = bed.ffill()
        
        if 'Time Bucket (Asia/Calcutta)' in ene.columns:
            ene['DateTime'] = pd.to_datetime(ene['Time Bucket (Asia/Calcutta)'])
            ene.drop(columns=['Time Bucket (Asia/Calcutta)'], inplace=True)
        ene.sort_values('DateTime', inplace=True)
        ene.set_index('DateTime', inplace=True)
        ene.rename(columns={
            'light + fan - kWatts ': 'Light_Fan_kW',
            'Computer - kWatts': 'Computer_kW',
            'Air Conditioner-kWatts': 'AC_kW',
            'Plug Load (kWatts)': 'PlugLoad_kW'
        }, inplace=True)
        
        bed_h = bed.resample('h').mean(numeric_only=True)
        ene_h = ene.resample('h').mean(numeric_only=True)
        df = pd.merge(bed_h, ene_h, left_index=True, right_index=True, how='inner').asfreq('h')
        df['Total_Power'] = df[['Computer_kW', 'Light_Fan_kW', 'AC_kW', 'PlugLoad_kW']].sum(axis=1, min_count=4)
        return df
    else:
        print("Using simulated hourly data (seed 42).")
        date_rng = pd.date_range(start='2023-01-01', periods=n_hours, freq='h')
        np.random.seed(42)
        
        t = np.arange(n_hours)
        hour = date_rng.hour.values
        dayofweek = date_rng.dayofweek.values
        is_weekend = (dayofweek >= 5).astype(int)
        
        # 1. Outdoor climate: Annual seasonality + Diurnal temperature and humidity cycle
        annual_cycle = np.sin(2 * np.pi * t / (24 * 365))
        daily_cycle = -np.cos(2 * np.pi * (hour - 4) / 24) # Peak heat at 4 PM, cool at 4 AM
        outdoor_temp = 22.0 + 8.0 * annual_cycle + 6.0 * daily_cycle + np.random.normal(0, 1.2, n_hours)
        outdoor_rh = np.clip(60.0 - 15.0 * daily_cycle + np.random.normal(0, 3.0, n_hours), 25.0, 95.0)
        outdoor_co2 = 410.0 + 15.0 * np.random.normal(0, 1.0, n_hours)
        
        # 2. Realistic Occupancy Schedule
        work_prob = np.where((hour >= 9) & (hour <= 18) & (is_weekend == 0), 0.88, 0.05)
        home_prob = np.where((is_weekend == 1) & (hour >= 10) & (hour <= 22), 0.70, 
                    np.where((hour >= 19) & (hour <= 23), 0.75, work_prob))
        occupancy = (np.random.uniform(0, 1, n_hours) < home_prob).astype(int)
        
        # 3. Indoor Climate with Building Envelope Thermal Inertia & CO2 Respiration
        indoor_temp = np.zeros(n_hours)
        indoor_temp[0] = 23.0
        for i in range(1, n_hours):
            indoor_temp[i] = 0.95 * indoor_temp[i-1] + 0.05 * outdoor_temp[i] + (0.4 if occupancy[i] else -0.1)
        indoor_temp += np.random.normal(0, 0.25, n_hours)
        
        indoor_co2 = np.zeros(n_hours)
        indoor_co2[0] = 450.0
        for i in range(1, n_hours):
            if occupancy[i]:
                indoor_co2[i] = min(1400.0, indoor_co2[i-1] * 0.96 + 95.0 + np.random.normal(0, 10.0))
            else:
                indoor_co2[i] = max(410.0, indoor_co2[i-1] * 0.92 + 35.0 + np.random.normal(0, 5.0))
        indoor_rh = np.clip(indoor_temp * -0.5 + 65.0 + 5.0 * occupancy + np.random.normal(0, 2.0, n_hours), 30.0, 80.0)
        
        # 4. Appliance Loads (kW)
        cooling_demand = np.maximum(0, indoor_temp - 22.5) * 0.8 + np.maximum(0, outdoor_temp - 24.0) * 0.4
        ac_kw = np.where(occupancy == 1, cooling_demand * 1.5 + np.random.exponential(0.08, n_hours), 0.05 + np.random.exponential(0.01, n_hours))
        ac_kw = np.clip(ac_kw, 0.0, 8.0)
        
        light_fan_kw = np.where(occupancy == 1, 0.40 + 0.30 * np.sin(np.pi * (hour % 24) / 24.0) + np.random.normal(0, 0.02, n_hours), 0.02 + np.random.normal(0, 0.002, n_hours))
        light_fan_kw = np.clip(light_fan_kw, 0.01, 1.2)
        
        computer_kw = np.where((occupancy == 1) & (hour >= 9) & (hour <= 22), 0.65 + np.random.normal(0, 0.03, n_hours), 0.08 + np.random.normal(0, 0.005, n_hours))
        computer_kw = np.clip(computer_kw, 0.05, 1.5)
        
        plug_kw = 0.15 + 0.30 * occupancy + np.random.exponential(0.03, n_hours)
        total_power = ac_kw + light_fan_kw + computer_kw + plug_kw
        
        df = pd.DataFrame({
            'Outdoor_Temp': outdoor_temp,
            'Outdoor_RH': outdoor_rh,
            'Outdoor_CO2': outdoor_co2,
            'Indoor_Temp': indoor_temp,
            'Indoor_RH': indoor_rh,
            'Indoor_CO2': indoor_co2,
            'Computer_kW': computer_kw,
            'Light_Fan_kW': light_fan_kw,
            'AC_kW': ac_kw,
            'PlugLoad_kW': plug_kw,
            'Total_Power': total_power
        }, index=date_rng)
        return df

def remove_ts_outliers(df, window_size=6, threshold=3.0):
    """Filters extreme outliers using rolling window statistics."""
    cleaned_df = df.copy()
    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        roll_mean = cleaned_df[col].rolling(window=window_size, center=True).mean()
        roll_std = cleaned_df[col].rolling(window=window_size, center=True).std().replace(0, np.nan)
        z_score = ((cleaned_df[col] - roll_mean) / roll_std).abs()
        cleaned_df[col] = np.where(z_score > threshold, roll_mean, cleaned_df[col])
        
    return cleaned_df.bfill().ffill()
