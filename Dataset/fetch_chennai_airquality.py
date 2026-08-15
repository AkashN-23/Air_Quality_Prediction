import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
import time

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession('.cache', expire_after = -1)
retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
openmeteo = openmeteo_requests.Client(session = retry_session)

# Define multiple nodes across Chennai to form a spatial graph
nodes = {
    "N1_Manali": {"lat": 13.1654, "lon": 80.2608},       # Industrial (North)
    "N2_Nungambakkam": {"lat": 13.0614, "lon": 80.2427}, # Commercial/Central
    "N3_Velachery": {"lat": 12.9774, "lon": 80.2227},    # Residential (South)
    "N4_BesantNagar": {"lat": 12.9996, "lon": 80.2678},  # Coastal (East)
    "N5_Ambattur": {"lat": 13.1143, "lon": 80.1548}      # Industrial (West)
}

# We define our timeframe: Jan 2024 to July 2026
start_date = "2024-01-01"
end_date = "2026-08-15"

all_data = []

for node_id, coords in nodes.items():
    latitude = coords["lat"]
    longitude = coords["lon"]
    
    print(f"Fetching data for {node_id} ({latitude}, {longitude})...")
    
    # ---------------------------------------------------------
    # 1. Fetch Air Quality Data (Pollutants)
    # ---------------------------------------------------------
    url_aq = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params_aq = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"],
        "timezone": "Asia/Kolkata"
    }
    
    responses_aq = openmeteo.weather_api(url_aq, params=params_aq)
    response_aq = responses_aq[0]
    hourly_aq = response_aq.Hourly()
    
    # Extract pollutant arrays
    hourly_pm10 = hourly_aq.Variables(0).ValuesAsNumpy()
    hourly_pm2_5 = hourly_aq.Variables(1).ValuesAsNumpy()
    hourly_co = hourly_aq.Variables(2).ValuesAsNumpy()
    hourly_no2 = hourly_aq.Variables(3).ValuesAsNumpy()
    hourly_so2 = hourly_aq.Variables(4).ValuesAsNumpy()
    hourly_o3 = hourly_aq.Variables(5).ValuesAsNumpy()
    
    # Create the base Datetime Index
    date_range = pd.date_range(
        start=pd.to_datetime(hourly_aq.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly_aq.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly_aq.Interval()),
        inclusive="left"
    )
    
    # Initialize DataFrame with pollutants
    df = pd.DataFrame(index=date_range)
    df["PM10"] = hourly_pm10
    df["PM2_5"] = hourly_pm2_5
    df["CO"] = hourly_co
    df["NO2"] = hourly_no2
    df["SO2"] = hourly_so2
    df["O3"] = hourly_o3
    
    # ---------------------------------------------------------
    # 2. Fetch Historical Weather Data (Wind)
    # ---------------------------------------------------------
    url_weather = "https://archive-api.open-meteo.com/v1/archive"
    params_weather = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["wind_speed_10m", "wind_direction_10m"],
        "timezone": "Asia/Kolkata"
    }
    
    responses_weather = openmeteo.weather_api(url_weather, params=params_weather)
    response_weather = responses_weather[0]
    hourly_weather = response_weather.Hourly()
    
    # Add wind data to the dataframe
    df["Wind_Speed_10m"] = hourly_weather.Variables(0).ValuesAsNumpy()
    df["Wind_Direction_10m"] = hourly_weather.Variables(1).ValuesAsNumpy()
    
    # Add Node Info
    df["Node_ID"] = node_id
    df["Latitude"] = latitude
    df["Longitude"] = longitude
    
    all_data.append(df)
    time.sleep(1) # Be nice to the API

# ---------------------------------------------------------
# 3. Clean up and Save
# ---------------------------------------------------------
# Combine all nodes into one DataFrame
final_df = pd.concat(all_data)

# Convert timezone to IST (Chennai local time)
final_df.index = final_df.index.tz_convert('Asia/Kolkata')
final_df.index.name = 'Datetime'

# Save to CSV
filename = "chennai_air_quality_multi_node_2024_2026.csv"
final_df.to_csv(filename)

print(f"Success! Saved {len(final_df)} hourly records across {len(nodes)} nodes to {filename}")
print(final_df.head())