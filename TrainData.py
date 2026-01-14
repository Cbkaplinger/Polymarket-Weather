import pandas as pd
import numpy as np
import openmeteo_requests
import requests_cache
from retry_requests import retry
from meteostat import Hourly, Stations
from datetime import datetime

LGA_LAT = 40.7769
LGA_LON = -73.8740
START_DATE = datetime(1973, 1, 1)
END_DATE = datetime.now()

cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)


def build_lga_training_df(
    start_date: datetime = START_DATE,
    end_date: datetime = END_DATE,
    tolerance_minutes: int = 15
) -> pd.DataFrame:
    """Return merged ERA5 + LGA observations (df_train)."""

    # --- ERA5 history ---
    url_hist = "https://archive-api.open-meteo.com/v1/archive"
    params_hist = {
        "latitude": LGA_LAT,
        "longitude": LGA_LON,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "hourly": [
            "temperature_2m", "relative_humidity_2m", "precipitation",
            "surface_pressure", "cloud_cover", "wind_speed_10m",
            "wind_direction_10m", "shortwave_radiation"
        ],
        "timezone": "America/New_York"
    }

    responses = openmeteo.weather_api(url_hist, params=params_hist)
    response = responses[0]
    hourly = response.Hourly()

    data_hist = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
    }
    vars_list = [
        "temperature_2m", "relative_humidity_2m", "precipitation",
        "surface_pressure", "cloud_cover", "wind_speed_10m",
        "wind_direction_10m", "shortwave_radiation"
    ]
    for i, var in enumerate(vars_list):
        data_hist[var] = hourly.Variables(i).ValuesAsNumpy()

    df_era5 = pd.DataFrame(data_hist).set_index("date")
    df_era5.index = df_era5.index.tz_convert("America/New_York")

    # Feature engineering
    df_era5["Temp_F"] = (df_era5["temperature_2m"] * 9/5) + 32
    wind_rads = np.deg2rad(df_era5["wind_direction_10m"])
    df_era5["Wind_Sin"] = np.sin(wind_rads)
    df_era5["Wind_Cos"] = np.cos(wind_rads)
    df_era5["Hour_Sin"] = np.sin(2 * np.pi * df_era5.index.hour / 24)
    df_era5["Hour_Cos"] = np.cos(2 * np.pi * df_era5.index.hour / 24)
    df_era5["DayOfYear_Sin"] = np.sin(2 * np.pi * df_era5.index.dayofyear / 365.25)
    df_era5["DayOfYear_Cos"] = np.cos(2 * np.pi * df_era5.index.dayofyear / 365.25)
    df_era5 = df_era5.drop(columns=["temperature_2m", "wind_direction_10m"]).round(2)

    # --- LGA observations ---
    try:
        data_obs = Hourly('72503', start_date, end_date).fetch()
    except Exception:
        stations = Stations().identifier('72503')
        station_row = stations.fetch(1)
        data_obs = Hourly(station_row, start_date, end_date).fetch()

    df_lga = pd.DataFrame(index=data_obs.index)
    df_lga["Obs_Temp_F"] = (data_obs["temp"] * 9/5) + 32
    df_lga.index = df_lga.index.tz_localize("UTC").tz_convert("America/New_York")

    # --- Merge ---
    df_train = pd.merge_asof(
        df_era5.sort_index(),
        df_lga.sort_index(),
        left_index=True,
        right_index=True,
        direction="nearest",
        tolerance=pd.Timedelta(minutes=tolerance_minutes)
    ).dropna(subset=["Obs_Temp_F"])

    return df_train