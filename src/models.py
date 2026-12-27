import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import StackingRegressor, RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.compose import TransformedTargetRegressor
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

def build_stacking_forecaster(random_state=42):
    """Builds a high-accuracy multi-model Stacking Regressor with log-target transformation."""
    from xgboost import XGBRegressor

    base_estimators = [
        ('xgb', XGBRegressor(
            n_estimators=250, 
            learning_rate=0.04, 
            max_depth=5, 
            subsample=0.85, 
            colsample_bytree=0.85, 
            random_state=random_state, 
            n_jobs=-1
        )),
        ('hgbr', HistGradientBoostingRegressor(
            max_iter=250, 
            learning_rate=0.04, 
            max_depth=6, 
            random_state=random_state
        )),
        ('rf', RandomForestRegressor(
            n_estimators=150, 
            max_depth=10, 
            min_samples_leaf=3, 
            random_state=random_state, 
            n_jobs=-1
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=100, 
            max_depth=10, 
            min_samples_leaf=3, 
            random_state=random_state, 
            n_jobs=-1
        ))
    ]
    
    meta_estimator = BayesianRidge()
    stacking = StackingRegressor(
        estimators=base_estimators, 
        final_estimator=meta_estimator, 
        cv=KFold(n_splits=3, shuffle=False), 
        n_jobs=-1
    )
    
    forecaster = TransformedTargetRegressor(
        regressor=stacking, 
        func=np.log1p, 
        inverse_func=np.expm1
    )
    return forecaster

def cluster_occupancy_gmm(df, feature_cols, n_components=3, random_state=42):
    """Detects occupancy states via Gaussian Mixture Models (GMM)."""
    X = df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=random_state)
    clusters = gmm.fit_predict(X_scaled)
    probs = gmm.predict_proba(X_scaled)
    
    result_df = pd.DataFrame(index=df.index)
    result_df['Occupancy_Cluster'] = clusters
    for i in range(n_components):
        result_df[f'Prob_Cluster_{i}'] = probs[:, i]
        
    return gmm, result_df, scaler
