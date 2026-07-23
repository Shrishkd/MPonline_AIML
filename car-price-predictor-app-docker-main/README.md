# Car Price Prediction System (Dockerized)

An end-to-end Machine Learning web application that predicts the resale price of a car based on its historical specifications and features. The system encapsulates data transformations, a trained Random Forest Regressor model, and a Flask backend inside a Docker container for portable deployment.

---

## Tech Stack

* **Core Language:** Python 3.10
* **Containerization:** Docker
* **Machine Learning:** Scikit-learn, Pandas, NumPy
* **Backend:** Flask
* **Production Server:** Gunicorn (WSGI)
* **Model Serialization:** Pickle

---

## Project Structure

```text
car-price-predictor/
│
├── static/
│   └── style.css            # UI styles
│
├── templates/
│   └── index.html           # Frontend prediction form
│
├── app.py                   # Flask application
├── train.py                 # Dataset download and model training
├── car_price_model.pkl      # Serialized Random Forest model
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container configuration
└── .gitignore
```

---

## Dataset & Features

The model uses the **Vehicle Dataset from CarDekho** (available on Kaggle). Predictions are made directly from the trained model with no fallback values.

| Feature | Type | Description |
| --- | --- | --- |
| **Present Price** | Continuous | Current showroom valuation (in Lakhs) |
| **Kilometers Driven** | Discrete | Total mileage |
| **Fuel Type** | Categorical | Petrol: 0, Diesel: 1, CNG: 2 |
| **Seller Type** | Categorical | Dealer: 0, Individual: 1 |
| **Transmission** | Categorical | Manual: 0, Automatic: 1 |
| **Owners History** | Discrete | Count of previous registered owners |
| **Car Age** | Continuous | Age in years |

---

## Local Setup

### Option A: Run without Docker

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Train the model (if needed):**
```bash
python train.py
```

3. **Start the development server:**
```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Option B: Run with Docker

```bash
docker build -t car-price-app .
docker run -p 10000:10000 car-price-app
```

Open `http://localhost:10000` in your browser.

---

## Cloud Deployment

The app is containerized and can be deployed to any platform that supports Docker (e.g. Railway, Fly.io, AWS ECS, Google Cloud Run). The container runs Gunicorn on port 10000.
