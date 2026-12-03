import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# 1. Setup Time Framework (90 days, 15-minute intervals)
start_date = datetime(2026, 10, 1, 0, 0)
intervals = 90 * 24 * 4  # 8640 day steps
time_stamps = [start_date + timedelta(minutes=15 * i) for i in range(intervals)]

data = {
    "Timestamp": time_stamps,
    "Hour": [ts.hour for ts in time_stamps],
    "Ambient_Temp": np.zeros(intervals),
    "Ambient_Humidity": np.zeros(intervals),
    "Soil_Moisture": np.zeros(intervals),
    "Soil_Temp": np.zeros(intervals),
    "Electrical_Conductivity": np.zeros(intervals),
    "Soil_pH": np.zeros(intervals),
    "Irrigation_State": np.zeros(intervals),
    "Fertigation_State": np.zeros(intervals),
    "Anomaly_Label": np.zeros(intervals)
}

# Initial baseline conditions for Tomato in Sahelian soil
current_sm = 35.0  # Field capacity percentage
current_ec = 1.4   # Optimal EC for tomatoes (dS/m)
current_ph = 6.2

for i, ts in enumerate(time_stamps):
    hour = ts.hour
    
    # 2. Simulate Sahelian Diurnal Weather Patterns (Monguno Dry Season)
    # Peak heat at 14:00 (up to 38°C), lowest at 05:00 (down to 18°C)
    temp_noise = np.random.normal(0, 0.5)
    data["Ambient_Temp"][i] = 28 + 10 * np.sin(2 * np.pi * (hour - 8) / 24) + temp_noise
    
    # Relative humidity is inversely proportional to temperature (Sahel dry air: 15% - 45%)
    data["Ambient_Humidity"][i] = 30 - 12 * np.sin(2 * np.pi * (hour - 8) / 24) + np.random.normal(0, 1.5)
    data["Ambient_Humidity"][i] = np.clip(data["Ambient_Humidity"][i], 10, 60)
    
    # Soil temp lags ambient temp by ~2 hours and is moderated by depth
    data["Soil_Temp"][i] = 26 + 5 * np.sin(2 * np.pi * (hour - 10) / 24) + np.random.normal(0, 0.2)
    
    # 3. Simulate Irrigation & Soil Moisture Decay
    # Higher ambient temperature and lower humidity accelerate evapotranspiration (moisture loss)
    evaporation_rate = 0.005 * (data["Ambient_Temp"][i] / 20.0) * (100 - data["Ambient_Humidity"][i]) / 50.0
    current_sm -= evaporation_rate
    
    # Trigger automated irrigation simulation rule if moisture drops too low
    if current_sm < 22.0:
        data["Irrigation_State"][i] = 1
        current_sm += 12.0  # Quick water replenishment
    current_sm = np.clip(current_sm, 12, 40)
    data["Soil_Moisture"][i] = current_sm
    
    # 4. Simulate Fertigation & EC/pH Dynamics
    # EC naturally drops slightly as plant absorbs nutrients, drops during pure watering (dilution)
    if data["Irrigation_State"][i] == 1 and data["Fertigation_State"][i-1] == 0:
        current_ec -= 0.15  # Water dilution effect
    else:
        current_ec -= 0.0005  # Plant root uptake
        
    # Trigger fertigation dosing simulation if EC drops below threshold
    if current_ec < 0.9:
        data["Fertigation_State"][i] = 1
        current_ec += 0.7  # Nutrient injection spike
        current_ph = 5.8   # Slight temporary acidification from liquid fertilizer injection
    else:
        current_ph += np.random.normal(0, 0.002) # Slow buffering shift
        
    current_ec = np.clip(current_ec, 0.4, 2.2)
    current_ph = np.clip(current_ph, 5.5, 7.2)
    data["Electrical_Conductivity"][i] = current_ec
    data["Soil_pH"][i] = current_ph

# 5. Inject Synthetic Data Anomalies (5% of data) for Anomaly Model Training
# Creates calibration drift, transmission packet loss, and physical hardware spikes
for i in range(intervals):
    if np.random.rand() < 0.02:  # 2% chance of spike/malfunction fault
        fault_type = np.random.choice(["spike", "drift", "zero"])
        data["Anomaly_Label"][i] = 1
        if fault_type == "spike":
            data["Soil_Moisture"][i] = 99.0  # Impossible high spike
        elif fault_type == "drift":
            data["Electrical_Conductivity"][i] = 0.1  # Dead circuit low drop
        elif fault_type == "zero":
            data["Ambient_Temp"][i] = -40.0  # Sensor disconnected default value

# Export to Dataframe
df = pd.DataFrame(data)
df.to_csv("monguno_precision_agric_data.csv", index=False)
print(f"Dataset generated successfully! Rows: {len(df)}")
