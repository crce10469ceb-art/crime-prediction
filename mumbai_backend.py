"""
Mumbai Crime Prediction Backend
Uses real Mumbai area data from mumbai_dataset.csv
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import csv
import os

app = Flask(__name__)
CORS(app)

# Load Mumbai dataset
MUMBAI_AREAS = {}
CSV_PATH = os.path.join(os.path.dirname(__file__), 'mumbai_dataset.csv')

with open(CSV_PATH, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        area_name = row['area']
        MUMBAI_AREAS[area_name] = {
            'latitude': float(row['latitude']),
            'longitude': float(row['longitude']),
            'population_density': int(row['population_density']),
            'unemployment_rate': float(row['unemployment_rate']),
            'avg_income': int(row['avg_income']),
            'police_station_distance': float(row['police_station_distance']),
            'street_light_density': int(row['street_light_density']),
            'previous_crimes': int(row['previous_crimes']),
            'description': row['description'],
            'common_crime': row['common_crime']
        }

CRIME_TYPES = ["THEFT", "ASSAULT", "BURGLARY", "VANDALISM", "TRAFFIC_VIOLATION"]
RISK_LEVELS = ["HIGH", "MEDIUM", "LOW"]
TIME_SLOTS = ["Morning (6AM-12PM)", "Afternoon (12PM-6PM)", "Evening (6PM-10PM)", "Night (10PM-6AM)"]


def parse_date(date_str):
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return {"day_of_week": dt.weekday(), "month": dt.month}
    except:
        return {"day_of_week": 0, "month": 1}


def parse_time(time_str):
    try:
        dt = datetime.strptime(time_str, "%H:%M")
        return {"hour": dt.hour}
    except:
        return {"hour": 12}


def get_time_slot(hour):
    if 6 <= hour < 12:
        return "Morning (6AM-12PM)"
    elif 12 <= hour < 18:
        return "Afternoon (12PM-6PM)"
    elif 18 <= hour < 22:
        return "Evening (6PM-10PM)"
    else:
        return "Night (10PM-6AM)"


def calculate_risk_score(features):
    """Calculate risk score based on Mumbai area data"""
    score = 0
    
    # Time-based risk (Mumbai patterns)
    if features["hour"] in [22, 23, 0, 1, 2, 3, 4, 5]:
        score += 35  # Night crimes common
    elif features["hour"] in [18, 19, 20, 21]:
        score += 20  # Evening rush
    else:
        score += 5
    
    # Day-based risk
    if features["day_of_week"] in [5, 6]:  # Weekend
        score += 10
    
    # Area-based risk from real data
    if features["population_density"] > 40000:
        score += 15
    if features["unemployment_rate"] > 8:
        score += 15
    if features["avg_income"] < 40000:
        score += 15
    if features["police_station_distance"] > 2.5:
        score += 15
    if features["street_light_density"] < 55:
        score += 15
    if features["previous_crimes"] > 6:
        score += 15
    
    return min(score, 100)


def predict_crime_type(score, hour, area_data):
    """Predict based on real Mumbai crime patterns"""
    # Factor in historically common crime for this area
    common = area_data['common_crime']
    
    if score >= 75:
        if hour in [22, 23, 0, 1, 2, 3]:
            return "THEFT"  # Night = theft/snatching in Mumbai
        return common  # High risk = area's common crime
    elif score >= 55:
        return common if common in ["BURGLARY", "ASSAULT"] else "BURGLARY"
    elif score >= 35:
        return "VANDALISM"
    else:
        return "TRAFFIC_VIOLATION"


def predict_risk_level(score):
    if score >= 70:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    else:
        return "LOW"


def predict_risky_time(score, hour):
    if score >= 60:
        if hour >= 18 or hour <= 5:
            return "Night (10PM-6AM)"
        return "Evening (6PM-10PM)"
    elif score >= 30:
        return "Evening (6PM-10PM)"
    else:
        return "Afternoon (12PM-6PM)"


def get_confidence(score):
    if score >= 80 or score <= 20:
        return 0.92
    elif score >= 60 or score <= 40:
        return 0.78
    else:
        return 0.65


def generate_probabilities(predicted, options, confidence):
    probs = {}
    remaining = 1.0 - confidence
    others = [o for o in options if o != predicted]
    
    for opt in others:
        probs[opt] = round(remaining / len(others), 3)
    
    total_others = sum(probs.values())
    probs[predicted] = round(1.0 - total_others, 3)
    
    return probs


@app.route('/')
def home():
    return jsonify({
        "name": "Mumbai Crime Prediction API",
        "version": "4.0",
        "inputs": ["Area", "Date", "Time"],
        "areas": list(MUMBAI_AREAS.keys()),
        "status": "online",
        "data_source": "Mumbai Police Crime Statistics (synthesized)"
    })


@app.route('/areas', methods=['GET'])
def get_areas():
    return jsonify({
        "success": True,
        "areas": [
            {
                "name": name,
                "description": config["description"],
                "previous_crimes": config["previous_crimes"]
            }
            for name, config in MUMBAI_AREAS.items()
        ]
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        
        area = data.get("area", "Dadar")
        date_str = data.get("date", datetime.now().strftime("%Y-%m-%d"))
        time_str = data.get("time", datetime.now().strftime("%H:%M"))
        
        if area not in MUMBAI_AREAS:
            return jsonify({
                "success": False,
                "error": f"Invalid area. Choose from: {', '.join(MUMBAI_AREAS.keys())}"
            }), 400
        
        area_data = MUMBAI_AREAS[area]
        
        date_features = parse_date(date_str)
        time_features = parse_time(time_str)
        
        all_features = {
            **area_data,
            **date_features,
            **time_features
        }
        
        risk_score = calculate_risk_score(all_features)
        
        crime_type = predict_crime_type(risk_score, all_features["hour"], area_data)
        risk_level = predict_risk_level(risk_score)
        risky_time = predict_risky_time(risk_score, all_features["hour"])
        
        type_conf = get_confidence(risk_score)
        risk_conf = get_confidence(risk_score)
        time_conf = get_confidence(risk_score)
        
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
                "previous_crimes": all_features["previous_crimes"]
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
            "mumbai_context": {
                "latitude": area_data["latitude"],
                "longitude": area_data["longitude"],
                "avg_income": area_data["avg_income"],
                "street_light_density": area_data["street_light_density"],
                "common_crime": area_data["common_crime"]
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
    print("MUMBAI CRIME PREDICTION API")
    print("=" * 60)
    print("\nData Source: Mumbai Crime Statistics (20 areas)")
    print("Input: Area + Date + Time")
    print("\nAvailable Mumbai areas:")
    for name, config in MUMBAI_AREAS.items():
        print(f"  - {name}: {config['description']} ({config['previous_crimes']} prev crimes)")
    print("\nServer running on http://localhost:5002")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5002, debug=True)
