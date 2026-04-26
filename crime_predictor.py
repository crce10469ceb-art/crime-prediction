"""
Crime Prediction System
A machine learning-based system for predicting crime hotspots and trends.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CrimePredictionSystem:
    """
    Main class for the Crime Prediction System.
    Uses Random Forest algorithm to predict crime types based on location, time, and other factors.
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = [
            'hour', 'day_of_week', 'month', 'latitude', 'longitude',
            'population_density', 'unemployment_rate', 'avg_income',
            'police_station_distance', 'street_light_density'
        ]
        self.is_trained = False
        
    def generate_sample_data(self, n_samples=10000):
        """
        Generate synthetic crime data for demonstration purposes.
        In production, this would be replaced with real crime data.
        """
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
            
            # Time-based factors
            if row['hour'] in [22, 23, 0, 1, 2, 3]:
                score += 3
            if row['day_of_week'] in [5, 6]:
                score += 1
                
            # Location-based factors
            if row['population_density'] > 30000:
                score += 2
            if row['unemployment_rate'] > 8:
                score += 2
            if row['avg_income'] < 40000:
                score += 2
            if row['police_station_distance'] > 3:
                score += 2
            if row['street_light_density'] < 20:
                score += 2
                
            # Determine crime type based on score
            if score >= 8:
                crime_types.append('THEFT')
            elif score >= 6:
                crime_types.append('ASSAULT')
            elif score >= 4:
                crime_types.append('BURGLARY')
            elif score >= 2:
                crime_types.append('VANDALISM')
            else:
                crime_types.append('TRAFFIC_VIOLATION')
                
        df['crime_type'] = crime_types
        return df
    
    def preprocess_data(self, df):
        """
        Preprocess the data for training.
        """
        X = df[self.feature_columns].copy()
        y = df['crime_type'].copy()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        return X_scaled, y_encoded
    
    def train(self, df=None):
        """
        Train the crime prediction model.
        """
        if df is None:
            print("Generating sample training data...")
            df = self.generate_sample_data()
            
        print(f"Training with {len(df)} samples...")
        
        X, y = self.preprocess_data(df)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train Random Forest model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nModel Training Complete!")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred, 
            target_names=self.label_encoder.classes_
        ))
        
        self.is_trained = True
        return accuracy
    
    def predict(self, features_dict):
        """
        Predict crime type for given features.
        
        Args:
            features_dict: Dictionary containing feature values
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions!")
            
        # Create feature array
        features = np.array([[
            features_dict.get('hour', 12),
            features_dict.get('day_of_week', 0),
            features_dict.get('month', 1),
            features_dict.get('latitude', 40.75),
            features_dict.get('longitude', -73.95),
            features_dict.get('population_density', 20000),
            features_dict.get('unemployment_rate', 5.0),
            features_dict.get('avg_income', 60000),
            features_dict.get('police_station_distance', 2.0),
            features_dict.get('street_light_density', 50)
        ]])
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        crime_type = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get probability for each class
        class_probabilities = {
            self.label_encoder.inverse_transform([i])[0]: prob 
            for i, prob in enumerate(probabilities)
        }
        
        return {
            'predicted_crime': crime_type,
            'confidence': float(max(probabilities)),
            'all_probabilities': class_probabilities,
            'risk_level': self._get_risk_level(crime_type),
            'timestamp': datetime.now().isoformat()
        }
    
    def _get_risk_level(self, crime_type):
        """
        Determine risk level based on crime type.
        """
        risk_levels = {
            'THEFT': 'HIGH',
            'ASSAULT': 'HIGH',
            'BURGLARY': 'MEDIUM',
            'VANDALISM': 'MEDIUM',
            'TRAFFIC_VIOLATION': 'LOW'
        }
        return risk_levels.get(crime_type, 'UNKNOWN')
    
    def get_feature_importance(self):
        """
        Get feature importance from the trained model.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
            
        importance = self.model.feature_importances_
        return dict(zip(self.feature_columns, importance))
    
    def predict_hotspot(self, locations):
        """
        Predict crime hotspots for multiple locations.
        
        Args:
            locations: List of dictionaries containing location features
            
        Returns:
            List of prediction results
        """
        results = []
        for location in locations:
            result = self.predict(location)
            result['location'] = {
                'latitude': location.get('latitude'),
                'longitude': location.get('longitude')
            }
            results.append(result)
        return results
    
    def save_model(self, filepath='crime_model.json'):
        """
        Save model metadata to JSON file.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving!")
            
        model_data = {
            'feature_importance': self.get_feature_importance(),
            'classes': list(self.label_encoder.classes_),
            'feature_columns': self.feature_columns,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=2)
            
        print(f"Model metadata saved to {filepath}")


def main():
    """
    Main function to demonstrate the Crime Prediction System.
    """
    print("=" * 60)
    print("CRIME PREDICTION SYSTEM")
    print("AI Lab Mini Project")
    print("=" * 60)
    
    # Initialize system
    cps = CrimePredictionSystem()
    
    # Train model
    print("\n[1] Training Model...")
    accuracy = cps.train()
    
    # Show feature importance
    print("\n[2] Feature Importance:")
    importance = cps.get_feature_importance()
    for feature, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feature}: {imp:.4f}")
    
    # Make predictions
    print("\n[3] Sample Predictions:")
    
    # High risk scenario
    high_risk = {
        'hour': 2,
        'day_of_week': 6,
        'latitude': 40.75,
        'longitude': -73.95,
        'population_density': 45000,
        'unemployment_rate': 12.0,
        'avg_income': 25000,
        'police_station_distance': 4.5,
        'street_light_density': 10
    }
    
    result = cps.predict(high_risk)
    print(f"\n  High Risk Scenario (2 AM, Saturday):")
    print(f"    Predicted Crime: {result['predicted_crime']}")
    print(f"    Confidence: {result['confidence']:.2%}")
    print(f"    Risk Level: {result['risk_level']}")
    
    # Low risk scenario
    low_risk = {
        'hour': 14,
        'day_of_week': 2,
        'latitude': 40.78,
        'longitude': -73.92,
        'population_density': 15000,
        'unemployment_rate': 3.5,
        'avg_income': 120000,
        'police_station_distance': 0.5,
        'street_light_density': 80
    }
    
    result = cps.predict(low_risk)
    print(f"\n  Low Risk Scenario (2 PM, Tuesday):")
    print(f"    Predicted Crime: {result['predicted_crime']}")
    print(f"    Confidence: {result['confidence']:.2%}")
    print(f"    Risk Level: {result['risk_level']}")
    
    # Hotspot prediction
    print("\n[4] Hotspot Analysis:")
    locations = [
        {'latitude': 40.71, 'longitude': -73.99, 'hour': 23},
        {'latitude': 40.75, 'longitude': -73.95, 'hour': 14},
        {'latitude': 40.78, 'longitude': -73.92, 'hour': 3}
    ]
    
    hotspots = cps.predict_hotspot(locations)
    for i, hotspot in enumerate(hotspots, 1):
        print(f"  Location {i}: ({hotspot['location']['latitude']}, {hotspot['location']['longitude']})")
        print(f"    Predicted: {hotspot['predicted_crime']} (Risk: {hotspot['risk_level']})")
    
    # Save model
    print("\n[5] Saving Model...")
    cps.save_model()
    
    print("\n" + "=" * 60)
    print("CRIME PREDICTION SYSTEM READY")
    print("=" * 60)


if __name__ == "__main__":
    main()

