
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap

df = pd.read_csv("accidents.csv")

df.columns = df.columns.str.strip()

print("DATASET INFORMATION")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())
print("\nMissing Values:\n", df.isnull().sum())

column_map = {
    "date": ["Date", "Accident_Date", "Start_Time"],
    "time": ["Time", "Accident_Time"],
    "weather": ["Weather_Conditions", "Weather_Condition", "Weather"],
    "road": ["Road_Surface_Conditions", "Road_Condition", "Road_Surface"],
    "severity": ["Accident_Severity", "Severity"],
    "latitude": ["Latitude", "Latitude", "Start_Lat"],
    "longitude": ["Longitude", "Longitude", "Start_Lng"],
    "location": ["Local_Authority_(District)", "City", "Location"],
    "casualties": ["Number_of_Casualties", "Casualties"]
}

def find_column(names):
    for name in names:
        if name in df.columns:
            return name
    return None

columns = {key: find_column(value) for key, value in column_map.items()}

if columns["date"]:
    df[columns["date"]] = pd.to_datetime(df[columns["date"]], errors="coerce", dayfirst=True)
    df["Accident_Year"] = df[columns["date"]].dt.year
    df["Accident_Month"] = df[columns["date"]].dt.month
    df["Accident_Day"] = df[columns["date"]].dt.day
    df["Day_Name"] = df[columns["date"]].dt.day_name()

if columns["time"]:
    df["Accident_Hour"] = pd.to_datetime(
        df[columns["time"]].astype(str),
        format="mixed",
        errors="coerce"
    ).dt.hour

elif columns["date"]:
    df["Accident_Hour"] = df[columns["date"]].dt.hour

if "Accident_Hour" in df.columns:
    df["Time_Period"] = pd.cut(
        df["Accident_Hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"]
    )

print("\nDATA ANALYSIS")

if columns["severity"]:
    print("\nAccident Severity:\n")
    print(df[columns["severity"]].value_counts())

if columns["weather"]:
    print("\nWeather Conditions:\n")
    print(df[columns["weather"]].value_counts().head(10))

if columns["road"]:
    print("\nRoad Conditions:\n")
    print(df[columns["road"]].value_counts())

if columns["location"]:
    print("\nAccident Hotspots:\n")
    print(df[columns["location"]].value_counts().head(10))

if "Time_Period" in df.columns:
    print("\nAccidents by Time Period:\n")
    print(df["Time_Period"].value_counts())

sns.set_theme(style="whitegrid")

if "Accident_Year" in df.columns:
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x="Accident_Year")
    plt.title("Traffic Accidents by Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Accidents")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if "Time_Period" in df.columns:
    plt.figure(figsize=(9, 5))
    sns.countplot(data=df, x="Time_Period", order=["Morning", "Afternoon", "Evening", "Night"])
    plt.title("Accidents by Time of Day")
    plt.xlabel("Time Period")
    plt.ylabel("Number of Accidents")
    plt.tight_layout()
    plt.show()

if columns["weather"]:
    plt.figure(figsize=(12, 6))
    df[columns["weather"]].value_counts().head(10).plot(kind="bar")
    plt.title("Accidents Under Different Weather Conditions")
    plt.xlabel("Weather Conditions")
    plt.ylabel("Number of Accidents")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if columns["road"]:
    plt.figure(figsize=(10, 5))
    df[columns["road"]].value_counts().plot(kind="bar", color="orange")
    plt.title("Accidents Based on Road Conditions")
    plt.xlabel("Road Conditions")
    plt.ylabel("Number of Accidents")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if columns["severity"]:
    plt.figure(figsize=(8, 5))
    df[columns["severity"]].value_counts().plot(kind="pie", autopct="%1.1f%%")
    plt.title("Accident Severity Distribution")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()

if columns["location"]:
    top_locations = df[columns["location"]].value_counts().head(10)
    plt.figure(figsize=(12, 6))
    top_locations.plot(kind="bar", color="teal")
    plt.title("Top 10 Accident Hotspots")
    plt.xlabel("Location")
    plt.ylabel("Number of Accidents")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if columns["latitude"] and columns["longitude"]:
    df[columns["latitude"]] = pd.to_numeric(df[columns["latitude"]], errors="coerce")
    df[columns["longitude"]] = pd.to_numeric(df[columns["longitude"]], errors="coerce")

    map_data = df.dropna(subset=[columns["latitude"], columns["longitude"]])

    map_data = map_data[
        map_data[columns["latitude"]].between(-90, 90) &
        map_data[columns["longitude"]].between(-180, 180)
    ]

    if not map_data.empty:
        sample = map_data.sample(min(5000, len(map_data)), random_state=42)

        center_lat = sample[columns["latitude"]].mean()
        center_lon = sample[columns["longitude"]].mean()

        accident_map = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=6
        )

        heat_data = sample[
            [columns["latitude"], columns["longitude"]]
        ].values.tolist()

        HeatMap(heat_data, radius=12).add_to(accident_map)

        accident_map.save("accident_hotspot_map.html")

        print("\nAccident hotspot map saved successfully!")

print("\nFINAL SUMMARY")

print("Total Accidents:", len(df))

if columns["weather"]:
    print("Most Common Weather Condition:",
          df[columns["weather"]].mode()[0])

if columns["road"]:
    print("Most Common Road Condition:",
          df[columns["road"]].mode()[0])

if "Time_Period" in df.columns:
    print("Most Accident-Prone Time Period:",
          df["Time_Period"].value_counts().idxmax())

if columns["location"]:
    print("Highest Accident Location:",
          df[columns["location"]].value_counts().idxmax())

print("\nTRAFFIC ACCIDENT ANALYSIS COMPLETED SUCCESSFULLY")
