# Mumbai Crime Prediction System

An AI-powered crime prediction system built as an AI Lab mini-project. Uses machine learning (Random Forest) to predict crime types in Mumbai areas based on location, time, and demographic data.

## Model Accuracy

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **93.8%** |
| Dataset Size | 2,400 samples |
| Model | Random Forest (200 trees) |

## Per-Class Performance

| Crime Type | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| ASSAULT | 93.5% | 78.4% | 85.3% |
| BURGLARY | 71.4% | 90.9% | 80.0% |
| TRAFFIC_VIOLATION | 96.7% | 96.0% | 96.4% |
| VANDALISM | 92.6% | 93.8% | 93.2% |

## Feature Importance

| Feature | Importance |
|---------|-----------|
| **Hour of Day** | **75.5%** |
| Police Station Distance | 4.6% |
| Street Light Density | 4.6% |

## Tech Stack

- **Backend**: Python, Flask, scikit-learn (Random Forest)
- **Frontend**: React, Tailwind CSS
- **Dataset**: 20 real Mumbai areas with demographics

## Project Structure

```
crime-prediction/
├── mumbai_ml_backend.py    # ML backend API (port 5002)
├── mumbai_dataset.csv      # Mumbai area data (20 areas)
├── quick_test.py           # API test script
├── requirements.txt        # Python dependencies
├── frontend/               # React frontend
│   ├── src/
│   │   ├── App.js         # Main React component
│   │   ├── App.css        # Dark theme styles
│   │   └── index.js       # Entry point
│   ├── public/
│   └── package.json       # React dependencies
└── README.md              # This file
```

## Quick Start

### 1. Backend Setup

```bash
cd crime-prediction

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install flask flask-cors scikit-learn numpy

# Run ML backend
python mumbai_ml_backend.py
```

Backend runs on `http://localhost:5002`

### 2. Frontend Setup

```bash
cd crime-prediction/frontend

# Install dependencies
npm install

# Run React app
npm start
```

Frontend runs on `http://localhost:3000`

### 3. Test API

```bash
cd crime-prediction
python quick_test.py
```

## Mumbai Areas Covered

| Area | Population | Unemployment | Avg Income | Common Crime |
|------|-----------|-------------|-----------|-------------|
| Colaba | 35,000 | 8.5% | ₹55,000 | THEFT |
| Dadar | 42,000 | 7.2% | ₹48,000 | BURGLARY |
| Andheri West | 38,000 | 6.8% | ₹52,000 | THEFT |
| Andheri East | 45,000 | 7.5% | ₹45,000 | ASSAULT |
| Byculla | 52,000 | 11.5% | ₹32,000 | ASSAULT |
| Kurla | 48,000 | 9.8% | ₹35,000 | ASSAULT |
| Juhu | 22,000 | 4.5% | ₹95,000 | BURGLARY |
| Bandra West | 36,000 | 5.5% | ₹88,000 | THEFT |

And 12 more areas...

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| GET | `/areas` | List Mumbai areas |
| POST | `/predict` | Predict crime |
| GET | `/accuracy` | Model metrics |

## Sample Prediction

**Request:**
```json
POST /predict
{
  "area": "Kurla",
  "date": "2025-04-26",
  "time": "23:00"
}
```

**Response:**
```json
{
  "predictions": {
    "crime_type": {
      "predicted": "ASSAULT",
      "confidence": 1.0
    },
    "risk_level": {
      "predicted": "MEDIUM",
      "confidence": 0.7
    },
    "risky_time": {
      "predicted": "Night (10PM-6AM)"
    }
  },
  "model_accuracy": "93.8%"
}
```

## Authors

AI Lab Mini Project Team

## License

This project is for educational purposes.
