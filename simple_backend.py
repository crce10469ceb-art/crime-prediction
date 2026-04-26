"""
Simple Crime Prediction Backend
Accepts only 3 inputs: Area, Date, Time
Auto-generates all other features internally
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import random

app = Flask(__name__)
CORS(app)

# Area configurations with derived features
AREA_CONFIG = {
    "Downtown": {
        "latitude": 40.7128, "longitude": -74.0060,
        "population_density": 45000, "unemployment_rate": 12.5,
        "avg_income": 35000, "police_station_distance": 3.2,
        "street_light_density": 25, "previous_crime_count": 8,
        "description": "High density urban core"
    },
    "Suburbs": {
        "latitude": 40.7580, "longitude": -73.9855,
        "population_density": 8000, "unemployment_rate": 4.2,
        "avg_income": 95000, "police_station_distance": 1.1,
        "street_light_density": 75, "previous_crime_count": 1,
        "description": "Low density residential area"
    },
    "Industrial Zone": {
        "latitude": 40.7282, "longitude": -74.0776,
        "population_density": 5000, "unemployment_rate": 9.0,
        "avg_income": 42000, "police_station_distance": 4.5,
        "street_light_density": 15, "previous_crime_count": 5,
        "description": "Manufacturing and warehouses"
    },
    "Residential": {
        "latitude": 40.7484, "longitude": -73.9967,
        "population_density": 22000, "unemployment_rate": 5.5,
        "avg_income": 72000, "police_station_distance": 0.8,
        "street_light_density": 65, "previous_crime_count": 2,
        "description": "Family neighborhoods"
    },
    "Commercial District": {
        "latitude": 40.7614, "longitude": -73.9776,
        "population_density": 38000, "unemployment_rate": 7.0,
        "avg_income": 58000, "police_station_distance": 1.5,
        "street_light_density": 90, "previous_crime_count": 4,
        "description": "Shopping and business area"
    },
    "University Area": {
        "latitude": 40.8075, "longitude": -73.9626,
        "population_density": 30000, "unemployment_rate": 6.0,
        "avg_income": 28000, "police_station_distance": 2.0,
        "street_light_density": 80, "previous_crime_count": 3,
        "description": "College campus vicinity"
    }
}

CRIME_TYPES = ["THEFT", "ASSAULT", "BURGLARY", "VANDALISM", "TRAFFIC_VIOLATION"]
RISK_LEVELS = ["HIGH", "MEDIUM", "LOW"]
TIME_SLOTS = ["Morning (6AM-12PM)", "Afternoon (12PM-6PM)", "Evening (6PM-10PM)", "Night (10PM-6AM)"]


def parse_date(date_str):
    """Parse date string and extract features"""
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return {
            "day_of_week": dt.weekday(),  # 0=Monday
            "month": dt.month
        }
    except:
        return {"day_of_week": 0, "month": 1}


def parse_time(time_str):
    """Parse time string and extract hour"""
    try:
        dt = datetime.strptime(time_str, "%H:%M")
        return {"hour": dt.hour}
    except:
        return {"hour": 12}


def get_time_slot(hour):
    """Convert hour to time slot"""
    if 6 <= hour < 12:
        return "Morning (6AM-12PM)"
    elif 12 <= hour < 18:
        return "Afternoon (12PM-6PM)"
    elif 18 <= hour < 22:
        return "Evening (6PM-10PM)"
    else:
        return "Night (10PM-6AM)"


def calculate_risk_score(features):
    """Calculate risk score based on features"""
    score = 0
    
    # Time-based risk
    if features["hour"] in [22, 23, 0, 1, 2, 3, 4, 5]:
        score += 35
    elif features["hour"] in [18, 19, 20, 21]:
        score += 20
    else:
        score += 5
    
    # Day-based risk
    if features["day_of_week"] in [5, 6]:  # Weekend
        score += 10
    
    # Area-based risk
    if features["population_density"] > 30000:
        score += 15
    if features["unemployment_rate"] > 8:
        score += 15
    if features["avg_income"] < 40000:
        score += 15
    if features["police_station_distance"] > 3:
        score += 15
    if features["street_light_density"] < 30:
        score += 15
    if features["previous_crime_count"] > 5:
        score += 15
    
    return min(score, 100)


def predict_crime_type(score, hour):
    """Predict crime type based on risk score and time"""
    if score >= 75:
        if hour in [22, 23, 0, 1, 2, 3]:
            return "THEFT"
        return "ASSAULT"
    elif score >= 55:
        return "BURGLARY"
    elif score >= 35:
        return "VANDALISM"
    else:
        return "TRAFFIC_VIOLATION"


def predict_risk_level(score):
    """Predict risk level based on score"""
    if score >= 70:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    else:
        return "LOW"


def predict_risky_time(score, hour):
    """Predict risky time slot"""
    if score >= 60:
        if hour >= 18 or hour <= 5:
            return "Night (10PM-6AM)"
        return "Evening (6PM-10PM)"
    elif score >= 30:
        return "Evening (6PM-10PM)"
    else:
        return "Afternoon (12PM-6PM)"


def get_confidence(score):
    """Calculate confidence based on how extreme the score is"""
    if score >= 80 or score <= 20:
        return 0.92
    elif score >= 60 or score <= 40:
        return 0.78
    else:
        return 0.65


def generate_probabilities(predicted, options, confidence):
    """Generate probability distribution"""
    probs = {}
    remaining = 1.0 - confidence
    others = [o for o in options if o != predicted]
    
    for opt in others:
        probs[opt] = round(remaining / len(others), 3)
    
    # Small adjustment to ensure sum = 1
    total_others = sum(probs.values())
    probs[predicted] = round(1.0 - total_others, 3)
    
    return probs


@app.route('/')
def home():
    return jsonify({
        "name": "Crime Prediction API",
        "version": "3.0",
        "inputs": ["Area", "Date", "Time"],
        "areas": list(AREA_CONFIG.keys()),
        "status": "online"
    })


@app.route('/areas', methods=['GET'])
def get_areas():
    """Get all available areas"""
    return jsonify({
        "success": True,
        "areas": [
            {"name": name, "description": config["description"]}
            for name, config in AREA_CONFIG.items()
        ]
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint
    Input: { area, date (YYYY-MM-DD), time (HH:MM) }
    """
    try:
        data = request.get_json(silent=True) or {}
        
        area = data.get("area", "Downtown")
        date_str = data.get("date", datetime.now().strftime("%Y-%m-%d"))
        time_str = data.get("time", datetime.now().strftime("%H:%M"))
        
        # Validate area
        if area not in AREA_CONFIG:
            return jsonify({
                "success": False,
                "error": f"Invalid area. Choose from: {', '.join(AREA_CONFIG.keys())}"
            }), 400
        
        # Get area features
        area_features = AREA_CONFIG[area].copy()
        
        # Parse date and time
        date_features = parse_date(date_str)
        time_features = parse_time(time_str)
        
        # Combine all features
        all_features = {
            **area_features,
            **date_features,
            **time_features
        }
        
        # Calculate risk score
        risk_score = calculate_risk_score(all_features)
        
        # Make predictions
        crime_type = predict_crime_type(risk_score, all_features["hour"])
        risk_level = predict_risk_level(risk_score)
        risky_time = predict_risky_time(risk_score, all_features["hour"])
        
        # Calculate confidences
        type_conf = get_confidence(risk_score)
        risk_conf = get_confidence(risk_score)
        time_conf = get_confidence(risk_score)
        
        # Build response
        result = {
            "success": True,
            "input": {
                "area": area,
                "date": date_str,
                "time": time_str
            },
            "derived_features": {
                "hour": all_features["hour"],
                "day_of_week": all_features["day_of_week"],
                "month": all_features["month"],
                "population_density": all_features["population_density"],
                "unemployment_rate": all_features["unemployment_rate"],
                "police_station_distance": all_features["police_station_distance"],
                "previous_crimes": all_features["previous_crime_count"]
            },
            "risk_score": risk_score,
            "predictions": {
                "crime_type": {
                    "predicted": crime_type,
                    "confidence": type_conf,
                    "probabilities": generate_probabilities(crime_type, CRIME_TYPES, type_conf)
                },
                "risk_level": {
                    "predicted": risk_level,
                    "confidence": risk_conf,
                    "probabilities": generate_probabilities(risk_level, RISK_LEVELS, risk_conf)
                },
                "risky_time": {
                    "predicted": risky_time,
                    "confidence": time_conf,
                    "probabilities": generate_probabilities(risky_time, TIME_SLOTS, time_conf)
                }
            },
            "timestamp": datetime.now().isoformat()
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("CRIME PREDICTION API - Simple 3-Input Version")
    print("=" * 60)
    print("\nInput: Area + Date + Time")
    print("Backend auto-generates all other features")
    print("\nAvailable areas:")
    for name, config in AREA_CONFIG.items():
        print(f"  - {name}: {config['description']}")
    print("\nServer running on http://localhost:5001")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5001, debug=True)
