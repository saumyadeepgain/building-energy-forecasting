import pandas as pd
import numpy as np

def build_forecasting_feature_matrix(df, target_col='Total_Power'):
    """Engineers deep temporal, autoregressive, and physics interaction features."""
    data = df.copy()
    
    # 1. Cyclical Time Encodings
    hours = data.index.hour
    days = data.index.dayofweek
    months = data.index.month
    
    data['Hour_Sin'] = np.sin(2 * np.pi * hours / 24.0)
    data['Hour_Cos'] = np.cos(2 * np.pi * hours / 24.0)
    data['DayOfWeek_Sin'] = np.sin(2 * np.pi * days / 7.0)
    data['DayOfWeek_Cos'] = np.cos(2 * np.pi * days / 7.0)
    data['Month_Sin'] = np.sin(2 * np.pi * months / 12.0)
    data['Month_Cos'] = np.cos(2 * np.pi * months / 12.0)
    
    data['Is_Weekend'] = (days >= 5).astype(int)
    data['Working_Hour'] = ((hours >= 9) & (hours <= 18) & (data['Is_Weekend'] == 0)).astype(int)
    
    # 2. Environmental Differentials & Interactions
    if 'Outdoor_Temp' in data.columns and 'Indoor_Temp' in data.columns:
        data['Delta_Temp'] = data['Outdoor_Temp'] - data['Indoor_Temp']
        data['Temp_x_Occ'] = data['Indoor_Temp'] * data['Working_Hour']
        data['HourCos_x_Temp'] = data['Hour_Cos'] * data['Outdoor_Temp']
    if 'Indoor_CO2' in data.columns and 'Outdoor_CO2' in data.columns:
        data['Delta_CO2'] = data['Indoor_CO2'] - data['Outdoor_CO2']
        data['CO2_x_Occ'] = data['Indoor_CO2'] * data['Working_Hour']
        
    data['HourCos_x_DayCos'] = data['Hour_Cos'] * data['DayOfWeek_Cos']
    data['HourSin_x_DaySin'] = data['Hour_Sin'] * data['DayOfWeek_Sin']
    
    # 3. Dynamic Sensor Lags and Rates of Change
    sensor_cols = [c for c in ['Indoor_CO2', 'Indoor_Temp', 'Outdoor_Temp', 'Temperature (Indoor)', 'CO2 (Indoor)'] if c in data.columns]
    for col in sensor_cols:
        data[f'{col}_lag1'] = data[col].shift(1)
        data[f'{col}_lag2'] = data[col].shift(2)
        data[f'{col}_diff'] = data[col].diff()
        data[f'{col}_roll_mean_3'] = data[col].rolling(3).mean()
        data[f'{col}_roll_std_3'] = data[col].rolling(3).std()
        
    # 4. Target Autoregressive Lags (Shifted to prevent data leakage)
    if target_col in data.columns:
        for lag in [1, 2, 3, 4, 5, 6, 12, 23, 24, 25, 48, 168]:
            data[f'{target_col}_lag{lag}'] = data[target_col].shift(lag)
            
        data[f'{target_col}_diff1'] = data[f'{target_col}_lag1'] - data[f'{target_col}_lag2']
        data[f'{target_col}_diff24'] = data[f'{target_col}_lag1'] - data[f'{target_col}_lag24']
        data[f'{target_col}_diff168'] = data[f'{target_col}_lag1'] - data[f'{target_col}_lag168']
        
        shifted_target = data[target_col].shift(1)
        data[f'{target_col}_roll_mean_3'] = shifted_target.rolling(3).mean()
        data[f'{target_col}_roll_std_3'] = shifted_target.rolling(3).std()
        data[f'{target_col}_roll_min_3'] = shifted_target.rolling(3).min()
        data[f'{target_col}_roll_max_3'] = shifted_target.rolling(3).max()
        
        data[f'{target_col}_roll_mean_6'] = shifted_target.rolling(6).mean()
        data[f'{target_col}_roll_std_6'] = shifted_target.rolling(6).std()
        data[f'{target_col}_roll_mean_24'] = shifted_target.rolling(24).mean()
        data[f'{target_col}_roll_std_24'] = shifted_target.rolling(24).std()
        data[f'{target_col}_roll_min_24'] = shifted_target.rolling(24).min()
        data[f'{target_col}_roll_max_24'] = shifted_target.rolling(24).max()
        
        data[f'{target_col}_ewm_3'] = shifted_target.ewm(span=3).mean()
        data[f'{target_col}_ewm_12'] = shifted_target.ewm(span=12).mean()
        data[f'{target_col}_ewm_24'] = shifted_target.ewm(span=24).mean()
        
    data.dropna(inplace=True)
    return data
