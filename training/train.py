import sys
from pathlib import Path

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))


import pandas as pd
import joblib
from pathlib import Path
from sklearn.cluster import KMeans

from src.dataclean import clean_data
from src.columns import get_columns
from src.preprocessing import get_preprocessor

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/paddydataset.csv")

print("Dataset loaded successfully.")
print(f"Shape: {df.shape}")

# -----------------------------
# Clean Data
# -----------------------------
df = clean_data(df)

print("Dataset cleaned successfully.")

# -----------------------------
# Select Features
# -----------------------------
X = df.drop(columns=["Paddy yield(in Kg)"])

# -----------------------------
# Get Column Types
# -----------------------------
NUMERICAL_COLUMNS, CATEGORICAL_COLUMNS = get_columns(X)

# -----------------------------
# Create Preprocessor
# -----------------------------
preprocessor = get_preprocessor(
    NUMERICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
)

# -----------------------------
# Preprocess Data
# -----------------------------
X_processed = preprocessor.fit_transform(X)

print("Preprocessing completed.")

# -----------------------------
# Train KMeans Model
# -----------------------------
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10,
)

df["cluster"] = model.fit_predict(X_processed)

cluster_summary = df.groupby("cluster").mean(numeric_only=True)
print(cluster_summary)
# -----------------------------
# Save Models
# -----------------------------
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(preprocessor, MODEL_DIR / "preprocessor.pkl")
joblib.dump(model, MODEL_DIR / "cluster_model.pkl")

print("=================================")
print("Training completed successfully!")
print("=================================")