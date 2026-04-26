"""
Multi-Model Crime Prediction System
3 Models:
  - Model 1: Crime Type Prediction (Random Forest)
  - Model 2: Risk Level Prediction (Logistic Regression)
  - Model 3: Risky Time Slot Prediction (KNN)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class CrimeTypeModel:
    """Model 1: Predicts crime type (Theft, Assault, Burglary, etc.)"""
    
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.features = ['hour', 'day_of_week', 'month', 'latitude', 'longitude',
                        'population_density', 'unemployment_rate', 'avg_income',
                        'police_station_distance', 'street_light_density']
        self.is_trained = False
        
    def train(self, df):
        X = df[self.features].copy()
        y = df['crime_type'].copy()
        
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.is_trained = True
        return accuracy
    
    def predict(self, features_dict):
        features = np.array([[features_dict.get(f, 0) for f in self.features]])
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        crime_type = self.label_encoder.inverse_transform([prediction])[0]
        all_probs = {self.label_encoder.inverse_transform([i])[0]: float(p) 
                     for i, p in enumerate(probabilities)}
        
        return {
            'predicted_crime': crime_type,
            'confidence': float(max(probabilities)),
            'all_probabilities': all_probs
        }


class RiskLevelModel:
    """Model 2: Predicts risk level (High/Medium/Low)"""
    
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.features = ['hour', 'day_of_week', 'population_density', 'unemployment_rate',
                        'avg_income', 'police_station_distance', 'street_light_density',
                        'previous_crime_count']
        self.is_trained = False
        
    def prepare_risk_labels(self, df):
        """Convert crime count to risk levels"""
        crime_counts = df.groupby(['latitude', 'longitude']).size().reset_index(name='crime_count')
        df = df.merge(crime_counts, on=['latitude', 'longitude'], how='left')
        
        # Define risk based on crime count
        def get_risk(count):
            if count >= 5:
                return 'HIGH'
            elif count >= 3:
                return 'MEDIUM'
            else:
                return 'LOW'
        
        df['risk_level'] = df['crime_count'].apply(get_risk)
        df['previous_crime_count'] = df['crime_count']
        return df
    
    def train(self, df):
        df = self.prepare_risk_labels(df)
        
        X = df[self.features].copy()
        y = df['risk_level'].copy()
        
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.is_trained = True
        return accuracy
    
    def predict(self, features_dict):
        features = np.array([[features_dict.get(f, 0) for f in self.features]])
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        risk = self.label_encoder.inverse_transform([prediction])[0]
        all_probs = {self.label_encoder.inverse_transform([i])[0]: float(p) 
                     for i, p in enumerate(probabilities)}
        
        return {
            'risk_level': risk,
            'confidence': float(max(probabilities)),
            'all_probabilities': all_probs
        }


class RiskyTimeModel:
    """Model 3: Predicts risky time slot"""
    
    def __init__(self):
        self.model = KNeighborsClassifier(n_neighbors=5)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.features = ['day_of_week', 'month', 'latitude', 'longitude',
                        'population_density', 'unemployment_rate', 'avg_income',
                        'police_station_distance', 'street_light_density']
        self.is_trained = False
        
    def prepare_time_slots(self, df):
        """Convert hour to time slots"""
        def get_time_slot(hour):
            if 6 <= hour < 12:
                return 'Morning (6AM-12PM)'
            elif 12 <= hour < 18:
                return 'Afternoon (12PM-6PM)'
            elif 18 <= hour < 22:
                return 'Evening (6PM-10PM)'
            else:
                return 'Night (10PM-6AM)'
        
        df['time_slot'] = df['hour'].apply(get_time_slot)
        return df
    
    def train(self, df):
        df = self.prepare_time_slots(df)
        
        X = df[self.features].copy()
        y = df['time_slot'].copy()
        
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.is_trained = True
        return accuracy
    
    def predict(self, features_dict):
        features = np.array([[features_dict.get(f, 0) for f in self.features]])
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        time_slot = self.label_encoder.inverse_transform([prediction])[0]
        all_probs = {self.label_encoder.inverse_transform([i])[0]: float(p) 
                     for i, p in enumerate(probabilities)}
        
        return {
            'risky_time_slot': time_slot,
            'confidence': float(max(probabilities)),
            'all_probabilities': all_probs
        }


class MultiModelCrimeSystem:
    """Main system combining all 3 models"""
    
    def __init__(self):
        self.type_model = CrimeTypeModel()
        self.risk_model = RiskLevelModel()
        self.time_model = RiskyTimeModel()
        self.data = None
        
    def generate_data(self, n_samples=10000):
        np.random.seed(42)
        data = {
            'hour': np.random.randint(0, 24, n_samples),
            'day_of_week': np.random.randint(0, 7, n_samples),
            'month': np.random.randint(1, 13, n_samples),
            'latitude': np.random.uniform(40.7, 40.8, n_samples),
            'longitude': np.random.uniform(-74.0, -73.9, n_samples),
            'population_density': np.random.uniform(1000, 50000, n_samples),
            'unemployment_rate': np.random.uniform(2.0, 15.0, n_samples),
            'avg_income': np.random.uniform(20000, 150000, n_samples),
            'police_station_distance': np.random.uniform(0.1, 5.0, n_samples),
            'street_light_density': np.random.uniform(5, 100, n_samples),
        }
        df = pd.DataFrame(data)
        
        # Generate crime types based on features
        crime_types = []
        for _, row in df.iterrows():
            score = 0
            if row['hour'] in [22, 23, 0, 1, 2, 3]: score += 3
            if row['day_of_week'] in [5, 6]: score += 1
            if row['population_density'] > 30000: score += 2
            if row['unemployment_rate'] > 8: score += 2
            if row['avg_income'] < 40000: score += 2
            if row['police_station_distance'] > 3: score += 2
            if row['street_light_density'] < 20: score += 2
            
            if score >= 8: crime_types.append('THEFT')
            elif score >= 6: crime_types.append('ASSAULT')
            elif score >= 4: crime_types.append('BURGLARY')
            elif score >= 2: crime_types.append('VANDALISM')
            else: crime_types.append('TRAFFIC_VIOLATION')
        
        df['crime_type'] = crime_types
        self.data = df
        return df
    
    def train_all(self):
        print("=" * 60)
        print("TRAINING MULTI-MODEL CRIME PREDICTION SYSTEM")
        print("=" * 60)
        
        if self.data is None:
            self.generate_data()
        
        print("\n[1/3] Training Crime Type Model (Random Forest)...")
        acc1 = self.type_model.train(self.data)
        print(f"      Accuracy: {acc1:.4f}")
        
        print("\n[2/3] Training Risk Level Model (Logistic Regression)...")
        acc2 = self.risk_model.train(self.data)
        print(f"      Accuracy: {acc2:.4f}")
        
        print("\n[3/3] Training Risky Time Model (KNN)...")
        acc3 = self.time_model.train(self.data)
        print(f"      Accuracy: {acc3:.4f}")
        
        print("\n" + "=" * 60)
        print("ALL MODELS TRAINED SUCCESSFULLY!")
        print("=" * 60)
        
        return {'type_accuracy': acc1, 'risk_accuracy': acc2, 'time_accuracy': acc3}
    
    def predict_all(self, features_dict):
        result = {
            'crime_type': self.type_model.predict(features_dict),
            'risk_level': self.risk_model.predict(features_dict),
            'risky_time': self.time_model.predict(features_dict),
            'timestamp': datetime.now().isoformat()
        }
        return result


if __name__ == "__main__":
    system = MultiModelCrimeSystem()
    system.train_all()
    
    # Test prediction
    test_features = {
        'hour': 23,
        'day_of_week': 5,
        'month': 8,
        'latitude': 40.75,
        'longitude': -73.95,
        'population_density': 45000,
        'unemployment_rate': 12.0,
        'avg_income': 25000,
        'police_station_distance': 4.5,
        'street_light_density': 10,
        'previous_crime_count': 7
    }
    
    result = system.predict_all(test_features)
    print("\nTest Prediction:")
    print(json.dumps(result, indent=2))

