# run_forecast.py
import pandas as pd
import numpy as np
import joblib
import requests
import logging
import os
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# --- Configuration ---
LOG_FILE = 'artifacts/forecast_pipeline.log'
MODEL_PATH = 'artifacts/co2_forecast_model.pkl'
# In a real setup, this would be a secure URL to a data source
SIMULATED_API_URL = "https://example.com/api/co2/latest" 
# Ensure the artifacts directory exists
os.makedirs('artifacts', exist_ok=True)

# --- 1. Robust Logging Implementation ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, mode='a'),
        logging.StreamHandler()
    ]
)

# --- 2. Automated Data Fetching Function ---
def fetch_and_clean_data(api_url):
    """
    Fetches historical data and simulates appending new real-time data.
    """
    logging.info("Starting data fetch and aggregation...")
    try:
        # ⚠️ PRODUCTION MOCK: Use requests.get(api_url).json() in a real project
        # For demo, load local file and append a mock data point
        file_path = 'data/GlobalCO2Emissions.csv'
        if not os.path.exists(file_path):
             # Placeholder for data if running outside the original Kaggle environment
             logging.error(f"Data file not found at {file_path}. Cannot proceed.")
             # Create a minimal mock dataframe to prevent total crash
             df = pd.DataFrame({'Year': [2000, 2020], 'Emissions': [20000, 35000]})
        else:
             df = pd.read_csv(file_path)

        # Append a simulated new data point (e.g., from Q3 2024 report)
        new_data = pd.DataFrame({'Year': [2024], 'Emissions': [40500]})
        df = pd.concat([df, new_data], ignore_index=True)
        
        # Clean and aggregate (The SQL-like data transformation)
        df = df.rename(columns={'Year': 'year', 'Emissions': 'emission'}).dropna()
        df['year'] = df['year'].astype(int)
        df['emission'] = df['emission'].astype(float)
        yearly_df = df.groupby('year', observed=True)['emission'].sum().reset_index(name='total_emission')
        
        logging.info(f"Data ready. Total unique years: {yearly_df['year'].nunique()}.")
        return yearly_df
    
    except Exception as e:
        logging.critical(f"FATAL: Data pipeline failure: {e}")
        return None

# --- 3. Automated Retraining (The 'stream_and_refit' Core) ---
def stream_and_refit(yearly_df):
    """
    Loads old model, retrains on new data, calculates metrics, and saves new model.
    """
    start_time = datetime.now()
    logging.info("Initiating automated stream_and_refit...")

    X = yearly_df[['year']]
    y = yearly_df['total_emission']
    
    # Check for existing model to track performance degradation
    initial_r2 = None
    if os.path.exists(MODEL_PATH):
        try:
            old_model = joblib.load(MODEL_PATH)
            # Score the old model against the *latest* data
            old_predictions = old_model.predict(X)
            initial_r2 = r2_score(y, old_predictions)
            logging.info(f"Existing model loaded. Old R² against new data: {initial_r2:.4f}")
        except Exception as e:
            logging.warning(f"Could not load or score old model for comparison: {e}")

    # Train the NEW model
    model = LinearRegression()
    model.fit(X, y)

    # Calculate NEW model performance metrics
    new_predictions = model.predict(X)
    new_r2 = r2_score(y, new_predictions)
    new_rmse = np.sqrt(mean_squared_error(y, new_predictions))
    
    # Save the NEW, retrained model (Model Persistence)
    joblib.dump(model, MODEL_PATH)
    
    # --- Logging the Final Result ---
    duration = datetime.now() - start_time
    log_message = (
        f"--- MLOps Refit Success ---\n"
        f"  Total Retrain Time: {duration.total_seconds():.2f} seconds\n"
        f"  Total Data Points Used: {len(X)}\n"
        f"  New Model R² Score: {new_r2:.4f}\n"
        f"  New Model RMSE: {new_rmse:.2f} Mt\n"
    )
    if initial_r2 is not None:
        performance_change = new_r2 - initial_r2
        log_message += f"  R² Change (Improvement is positive): {performance_change:.4f}\n"

    logging.info(log_message)
    return model

# --- Main Execution Block (The Scheduled Task) ---
if __name__ == "__main__":
    logging.info("==============================================")
    logging.info(f"  SCHEDULER ACTIVATED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info("==============================================")

    # 1. Fetch Data
    latest_data = fetch_and_clean_data(SIMULATED_API_URL)
    
    if latest_data is not None and not latest_data.empty:
        # 2. Retrain Model
        final_model = stream_and_refit(latest_data)
        
        # 3. Log a key business forecast for monitoring dashboards
        forecast_2040 = final_model.predict(np.array([2040]).reshape(-1, 1))[0]
        logging.info(f"⭐ Business Insight: Key Forecast for 2040 is {forecast_2040:.2f} Mt.")
    else:
        logging.warning("Execution aborted: Data was empty or failed to load.")