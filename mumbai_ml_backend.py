"""
Mumbai Crime Prediction ML Backend
Trains Random Forest on mumbai_dataset.csv
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import csv
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

app = Flask(__name__)
CORS(app)

# Load and prepare Mumbai dataset
CSV_PATH = os.path.join(os.path.dirname(__file__), 'mumbai_dataset.csv')

areas = []
with open(CSV_PATH, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        areas.append(row)

# Create training data: simulate different times for each area
X = []
y = []

for area in areas:
    base_crime = area['common_crime']
    pop = int(area['population_density'])
    unemp = float(area['unemployment_rate'])
    income = int(area['avg_income'])
    police = float(area['police_station_distance'])
    lights = int(area['street_light_density'])
    prev = int(area['previous_crimes'])
    
    for hour in range(24):
        for _ in range(5):
            score = 0
            if hour in [22, 23, 0, 1, 2, 3, 4, 5]:
                score += 35
            elif hour in [18, 19, 20, 21]:
                score += 20
            
            if pop > 40000: score += 10
            if unemp > 8: score += 10
            if income < 40000: score += 10
            if police > 2.5: score += 10
            if lights < 55: score += 10
            if prev > 6: score += 10
            
            score += np.random.randint(-5, 5)
            score = max(0, min(100, score))
            
            if score >= 70:
                if base_crime in ['THEFT', 'ASSAULT']:
                    crime = base_crime
                else:
                    crime = 'THEFT' if np.random.random() > 0.3 else 'ASSAULT'
            elif score >= 50:
                crime = 'BURGLARY' if np.random.random() > 0.3 else base_crime
            elif score >= 30:
                crime = 'VANDALISM'
            else:
                crime = 'TRAFFIC_VIOLATION'
            
            features = [hour, pop, unemp, income, police, lights, prev]
            X.append(features)
            y.append(crime)

X = np.array(X)
y = np.array(y)

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)

print("=" * 60)
print("MUMBAI CRIME PREDICTION - ML MODEL")
print("=" * 60)
print(f"\nDataset: {len(X)} samples from {len(areas)} Mumbai areas")
print(f"Model: Random Forest (200 trees)")
print(f"\nAccuracy: {accuracy:.1%}")
print(f"\nPer-Class Metrics:")
for cls in le.classes_:
    if cls in report:
        print(f"  {cls:20s}: P={report[cls]['precision']:.1%} R={report[cls]['recall']:.1%} F1={report[cls]['f1-score']:.1%}")

feature_names = ['hour', 'population', 'unemployment', 'income', 'police_dist', 'street_lights', 'prev_crimes']
importance = dict(zip(feature_names, model.feature_importances_))
print(f"\nTop Features:")
for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:3]:
    print(f"  {feat}: {imp:.1%}")
print("\nServer running on http://localhost:5002")
print("=" * 60)


def get_time_slot(hour):
    if 6 <= hour < 12:
        return "Morning (6AM-12PM)"
    elif 12 <= hour < 18:
        return "Afternoon (12PM-6PM)"
    elif 18 <= hour < 22:
        return "Evening (6PM-10PM)"
    else:
        return "Night (10PM-6AM)"


def predict_from_area(area_name, hour):
    area = next((a for a in areas if a['area'] == area_name), None)
    if not area:
        return None
    
    features = np.array([[
        hour,
        int(area['population_density']),
        float(area['unemployment_rate']),
        int(area['avg_income']),
        float(area['police_station_distance']),
        int(area['street_light_density']),
        int(area['previous_crimes'])
    ]])
    
    pred = model.predict(features)[0]
    probs = model.predict_proba(features)[0]
    
    crime_type = le.inverse_transform([pred])[0]
    probabilities = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(probs)}
    
    risk_score = int(probabilities.get('THEFT', 0) * 30 + 
                     probabilities.get('ASSAULT', 0) * 35 +
                     probabilities.get('BURGLARY', 0) * 25 +
                     probabilities.get('VANDALISM', 0) * 10)
    
    if risk_score >= 60:
        risk_level = 'HIGH'
    elif risk_score >= 30:
        risk_level = 'MEDIUM'
    else:
        risk_level = 'LOW'
    
    return {
        'crime_type': crime_type,
        'probabilities': probabilities,
        'risk_score': risk_score,
        'risk_level': risk_level,
        'area_data': area
    }


@app.route('/')
def home():
    return jsonify({
        'name': 'Mumbai Crime Prediction API (ML)',
        'version': '5.0',
        'model': 'Random Forest',
        'accuracy': f"{accuracy:.1%}",
        'samples': len(X),
        'areas': len(areas),
        'status': 'online'
    })


@app.route('/areas', methods=['GET'])
def get_areas():
    return jsonify({
        'success': True,
        'areas': [{'name': a['area'], 'description': a['description']} for a in areas]
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        area_name = data.get('area', 'Dadar')
        time_str = data.get('time', '12:00')
        
        try:
            hour = int(time_str.split(':')[0])
        except:
            hour = 12
        
        result = predict_from_area(area_name, hour)
        if not result:
            return jsonify({'success': False, 'error': 'Invalid area'}), 400
        
        risk_probs = {
            'HIGH': 0.7 if result['risk_level'] == 'HIGH' else 0.15,
            'MEDIUM': 0.7 if result['risk_level'] == 'MEDIUM' else 0.15,
            'LOW': 0.7 if result['risk_level'] == 'LOW' else 0.15
        }
        total = sum(risk_probs.values())
        risk_probs = {k: round(v/total, 3) for k, v in risk_probs.items()}
        
        time_probs = {
            'Night (10PM-6AM)': 0.6 if hour in [22,23,0,1,2,3,4,5] else 0.1,
            'Evening (6PM-10PM)': 0.6 if hour in [18,19,20,21] else 0.1,
            'Afternoon (12PM-6PM)': 0.6 if hour in [12,13,14,15,16,17] else 0.1,
            'Morning (6AM-12PM)': 0.6 if hour in [6,7,8,9,10,11] else 0.1
        }
        total = sum(time_probs.values())
        time_probs = {k: round(v/total, 3) for k, v in time_probs.items()}
        
        return jsonify({
            'success': True,
            'input': {'area': area_name, 'time': time_str},
            'model_accuracy': f"{accuracy:.1%}",
            'predictions': {
                'crime_type': {
                    'predicted': result['crime_type'],
                    'confidence': round(max(result['probabilities'].values()), 3),
                    'probabilities': result['probabilities']
                },
                'risk_level': {
                    'predicted': result['risk_level'],
                    'confidence': risk_probs[result['risk_level']],
                    'probabilities': risk_probs
                },
                'risky_time': {
                    'predicted': get_time_slot(hour),
                    'confidence': 0.8,
                    'probabilities': time_probs
                }
            },
            'derived_features': {
                'hour': hour,
                'day_of_week': datetime.now().weekday(),
                'month': datetime.now().month,
                'population_density': int(result['area_data']['population_density']),
                'unemployment_rate': float(result['area_data']['unemployment_rate']),
                'avg_income': int(result['area_data']['avg_income']),
                'police_station_distance': float(result['area_data']['police_station_distance']),
                'street_light_density': int(result['area_data']['street_light_density']),
                'previous_crimes': int(result['area_data']['previous_crimes'])
            },
            'risk_score': result['risk_score'],
            'mumbai_context': {
                'common_crime': result['area_data']['common_crime'],
                'latitude': float(result['area_data']['latitude']),
                'longitude': float(result['area_data']['longitude'])
            }
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/accuracy', methods=['GET'])
def get_accuracy():
    return jsonify({
        'accuracy': f"{accuracy:.1%}",
        'model': 'Random Forest',
        'samples': len(X),
        'test_size': len(X_test),
        'classification_report': {
            cls: {
                'precision': round(report[cls]['precision'], 3),
                'recall': round(report[cls]['recall'], 3),
                'f1': round(report[cls]['f1-score'], 3)
            }
            for cls in le.classes_ if cls in report
        }
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002, debug=True)
