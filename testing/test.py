import sys
from pathlib import Path

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

import joblib
import pandas as pd

from src.dataclean import clean_data

# Load models
preprocessor = joblib.load("model/preprocessor.pkl")
model = joblib.load("model/cluster_model.pkl")

# Manual input
sample = pd.DataFrame([{
    "Hectares": 6,
    "Agriblock": "Cuddalore",
    "Variety": "CO_43",
    "Soil Types": "alluvial",
    "Seedrate(in Kg)": 150,
    "LP_Mainfield(in Tonnes)": 75,
    "Nursery": "dry",
    "Nursery area (Cents)": 120,
    "LP_nurseryarea(in Tonnes)": 6,
    "DAP_20days": 240,
    "Weed28D_thiobencarb": 12,
    "Urea_40Days": 162.78,
    "Potassh_50Days": 62.28,
    "Micronutrients_70Days": 90,
    "Pest_60Day(in ml)": 3600,
    "30DRain( in mm)": 19.6,
    "30DAI(in mm)": 20.4,
    "30_50DRain( in mm)": 187.2,
    "30_50DAI(in mm)": 270.8,
    "51_70DRain(in mm)": 167,
    "51_70AI(in mm)": 250,
    "71_105DRain(in mm)": 61,
    "71_105DAI(in mm)": 64,
    "Min temp_D1_D30": 18.5,
    "Max temp_D1_D30": 34,
    "Min temp_D31_D60": 16,
    "Max temp_D31_D60": 30,
    "Min temp_D61_D90": 15.5,
    "Max temp_D61_D90": 31,
    "Min temp_D91_D120": 16,
    "Max temp_D91_D120": 33,
    "Inst Wind Speed_D1_D30(in Knots)": 4,
    "Inst Wind Speed_D31_D60(in Knots)": 10,
    "Inst Wind Speed_D61_D90(in Knots)": 8,
    "Inst Wind Speed_D91_D120(in Knots)": 10,
    "Wind Direction_D1_D30": "SW",
    "Wind Direction_D31_D60": "W",
    "Wind Direction_D61_D90": "NNW",
    "Wind Direction_D91_D120": "WSW",
    "Relative Humidity_D1_D30": 72,
    "Relative Humidity_D31_D60": 78,
    "Relative Humidity_D61_D90": 88,
    "Relative Humidity_D91_D120": 85,
    "Trash(in bundles)": 540
}])

# Clean input
sample = clean_data(sample)

# Preprocess
sample_processed = preprocessor.transform(sample)

# Predict
cluster = model.predict(sample_processed)

print(f"Predicted Cluster: {cluster[0]}")

