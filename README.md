# 🌾 Paddy Agriculture Production Pattern Clustering using KMeans | FastAPI | Docker | CI/CD

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-green?logo=fastapi)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KMeans-orange?logo=scikitlearn)
![Docker](https://img.shields.io/badge/Docker-Container-blue?logo=docker)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-black?logo=githubactions)

---

# 📌 Overview

This project performs **Agricultural Production Pattern Clustering** using the **KMeans Clustering** algorithm. It demonstrates an end-to-end Machine Learning workflow covering data cleaning, preprocessing, feature transformation, model training, API deployment, Docker containerization, and CI/CD-ready project organization.

Unlike supervised learning, this project groups paddy cultivation records into clusters based on similarities in agricultural practices, environmental conditions, and weather patterns. The trained model is deployed as a **FastAPI REST API**, making it easy to integrate with web, desktop, or mobile applications.

The project follows an industry-style folder structure and is designed for production-ready deployment.

---

# 🚀 Features

* Data Cleaning
* Duplicate Record Removal
* Missing Value Handling
* Text Standardization
* Automatic Column Detection
* Feature Scaling
* One-Hot Encoding
* Scikit-learn Preprocessing Pipeline
* KMeans Clustering
* Model Serialization using Joblib
* FastAPI REST API
* JSON Prediction Endpoint
* Docker Containerization
* Docker Hub Ready
* CI/CD Ready Project Structure

---

# 🏗️ Project Structure

```text
paddy-clustering-api/

│
├── .github/
│   └── workflows/
│
├── app/
│   └── main.py
│
├── data/
│   └── paddydataset.csv
│
├── model/
│   ├── cluster_model.pkl
│   └── preprocessor.pkl
│
├── src/
│   ├── columns.py
│   ├── dataclean.py
│   └── preprocessing.py
│
├── training/
│   └── train.py
│
├── testing/
│   └── test.py
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🧠 Machine Learning Workflow

```text
Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Selection
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Scaling
      │
      ▼
One-Hot Encoding
      │
      ▼
KMeans Clustering
      │
      ▼
Model Serialization (.pkl)
      │
      ▼
FastAPI REST API
      │
      ▼
Docker Container
      │
      ▼
Deployment
```

---

# 📊 Dataset

The project uses a **Paddy Agriculture Production Dataset** containing cultivation, weather, fertilizer, and environmental information collected from different agricultural regions.

### Features include

* Hectares
* Agriblock
* Paddy Variety
* Soil Types
* Nursery Method
* Seed Rate
* Fertilizer Usage
* Pest Control
* Rainfall
* Temperature
* Wind Speed
* Wind Direction
* Relative Humidity
* Trash (Bundles)

Target column available in dataset:

```
Paddy yield(in Kg)
```

The target is excluded while training the clustering model and later used only for cluster analysis.

---

# 🛠 Technologies Used

* Python
* FastAPI
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Uvicorn
* Docker
* Git
* GitHub

---

# ⚙️ Data Cleaning

The preprocessing pipeline performs:

* Remove duplicate records
* Remove unnecessary spaces from text columns
* Handle missing numerical values
* Detect numerical columns automatically
* Detect categorical columns automatically
* Standardize categorical features
* Feature scaling using StandardScaler
* One-Hot Encoding using OneHotEncoder

---

# 🤖 Machine Learning Model

Algorithm

```
KMeans Clustering
```

Parameters

```python
KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)
```

---

# 📈 Cluster Analysis

The trained model groups paddy cultivation records into three agricultural production patterns.

Example output

| Cluster   | Description                      |
| --------- | -------------------------------- |
| Cluster 0 | Moderate Climate Farming Pattern |
| Cluster 1 | High Humidity Farming Pattern    |
| Cluster 2 | Warm & Windy Farming Pattern     |

---

# 🏋️ Train the Model

Run

```bash
python training/train.py
```

This generates

```text
model/

cluster_model.pkl

preprocessor.pkl
```

---

# 🌐 FastAPI REST API

Start the API

```bash
python -m uvicorn app.main:app --reload
```

Application runs on

```
http://127.0.0.1:8000
```

---

# 📡 API Endpoints

## Home Endpoint

### GET /

Returns

```json
{
  "message":"Paddy Clustering API is running"
}
```

---

## Prediction Endpoint

### POST /predict

Example Request

```json
{
"Hectares":6,
"Agriblock":"Cuddalore",
"Variety":"CO_43",
"Soil Types":"alluvial",
"Seedrate(in Kg)":150,
"LP_Mainfield(in Tonnes)":75,
"Nursery":"dry",
"Nursery area (Cents)":120,
"LP_nurseryarea(in Tonnes)":6,
"DAP_20days":240,
"Weed28D_thiobencarb":12,
"Urea_40Days":162.78,
"Potassh_50Days":62.28,
"Micronutrients_70Days":90,
"Pest_60Day(in ml)":3600,
"30DRain( in mm)":19.6,
"30DAI(in mm)":20.4,
"30_50DRain( in mm)":187.2,
"30_50DAI(in mm)":270.8,
"51_70DRain(in mm)":167,
"51_70AI(in mm)":250,
"71_105DRain(in mm)":61,
"71_105DAI(in mm)":64,
"Min temp_D1_D30":18.5,
"Max temp_D1_D30":34,
"Min temp_D31_D60":16,
"Max temp_D31_D60":30,
"Min temp_D61_D90":15.5,
"Max temp_D61_D90":31,
"Min temp_D91_D120":16,
"Max temp_D91_D120":33,
"Inst Wind Speed_D1_D30(in Knots)":4,
"Inst Wind Speed_D31_D60(in Knots)":10,
"Inst Wind Speed_D61_D90(in Knots)":8,
"Inst Wind Speed_D91_D120(in Knots)":10,
"Wind Direction_D1_D30":"SW",
"Wind Direction_D31_D60":"W",
"Wind Direction_D61_D90":"NNW",
"Wind Direction_D91_D120":"WSW",
"Relative Humidity_D1_D30":72,
"Relative Humidity_D31_D60":78,
"Relative Humidity_D61_D90":88,
"Relative Humidity_D91_D120":85,
"Trash(in bundles)":540
}
```

Example Response

```json
{
    "cluster":2,
    "description":"Warm & Windy Farming Pattern"
}
```

---

# 📖 API Documentation

Swagger UI

```
http://127.0.0.1:8000/docs
```

ReDoc

```
http://127.0.0.1:8000/redoc
```

---

# 🐳 Docker Containerization

## Build Docker Image

```bash
docker build -t paddy-clustering-api .
```

## Verify Docker Image

```bash
docker images
```

## Run Docker Container

```bash
docker run -p 8000:8000 paddy-clustering-api
```

Application will be available at

```
http://localhost:8000
```

---

# 🧪 API Testing

The API can be tested using

* Swagger UI
* Postman
* Thunder Client
* cURL
* Python Requests

---

# 📁 Model Files

After training

```text
model/

cluster_model.pkl

preprocessor.pkl
```

---

# 🔄 CI/CD

This project follows a CI/CD-ready architecture.

Current Implementation

* FastAPI REST API
* Docker Containerization
* Docker Image Build
* Docker Hub Ready

Planned Enhancements

* GitHub Actions
* Automated Testing
* Cloud Deployment
* Model Monitoring
* Automated Docker Build

---

# 🚀 Future Enhancements

* GitHub Actions CI/CD
* Docker Compose
* Kubernetes Deployment
* AWS Deployment
* Azure Deployment
* Streamlit Dashboard
* Cluster Visualization Dashboard
* Model Monitoring
* MLflow Integration

---

# 💼 Skills Demonstrated

* Machine Learning
* Unsupervised Learning
* KMeans Clustering
* Feature Engineering
* Data Cleaning
* Data Preprocessing
* Scikit-learn Pipelines
* FastAPI Development
* REST API Design
* Docker
* Docker Hub
* Git & GitHub
* CI/CD Concepts

---

# 👩‍💻 Author

**Nandhini**

GitHub: https://github.com/Nandhini0226

LinkedIn: *Add your LinkedIn profile here*

---

# 📄 License

This project is developed for learning, portfolio development, and demonstration purposes.
