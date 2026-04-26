"""
Example Client for Crime Prediction API
Demonstrates how to use the REST API endpoints.
"""

import requests
import json
from datetime import datetime


class CrimePredictionClient:
    """
    Client for interacting with the Crime Prediction API.
    """
    
    def __init__(self, base_url='http://localhost:5000'):
        self.base_url = base_url
        self.session = requests.Session()
        
    def check_health(self):
        """
        Check if the API server is running.
        """
        try:
            response = self.session.get(f"{self.base_url}/health")
            return response.json()
        except requests.exceptions.ConnectionError:
            return {'error': 'Cannot connect to server'}
            
    def get_info(self):
        """
        Get API information.
        """
        response = self.session.get(f"{self.base_url}/")
        return response.json()
        
    def predict(self, features):
        """
        Make a single prediction.
        
        Args:
            features: Dictionary with feature values
            
        Returns:
            Prediction result
        """
        response = self.session.post(
            f"{self.base_url}/predict",
            json=features,
            headers={'Content-Type': 'application/json'}
        )
        return response.json()
        
    def predict_batch(self, locations):
        """
        Make batch predictions.
        
        Args:
            locations: List of location dictionaries
            
        Returns:
            Batch prediction results
        """
        response = self.session.post(
            f"{self.base_url}/predict/batch",
            json={'locations': locations},
            headers={'Content-Type': 'application/json'}
        )
        return response.json()
        
    def get_feature_importance(self):
        """
        Get feature importance from the model.
        """
        response = self.session.get(f"{self.base_url}/features")
        return response.json()
        
    def get_classes(self):
        """
        Get crime type classes.
        """
        response = self.session.get(f"{self.base_url}/classes")
        return response.json()


def print_prediction(result):
    """
    Pretty print prediction result.
    """
    pred = result['prediction']
    
    print("\n" + "=" * 50)
    print("PREDICTION RESULT")
    print("=" * 50)
    print(f"Predicted Crime: {pred['predicted_crime']}")
    print(f"Confidence: {pred['confidence']:.2%}")
    print(f"Risk Level: {pred['risk_level']}")
    print(f"Timestamp: {pred['timestamp']}")
    
    print("\nAll Probabilities:")
    for crime, prob in sorted(pred['all_probabilities'].items(), 
                              key=lambda x: x[1], reverse=True):
        bar = "█" * int(prob * 30)
        print(f"  {crime:20s}: {prob:.2%} {bar}")
    print("=" * 50)


def demo():
    """
    Demonstrate the Crime Prediction API client.
    """
    print("=" * 60)
    print("CRIME PREDICTION API CLIENT DEMO")
    print("=" * 60)
    
    client = CrimePredictionClient()
    
    # Check health
    print("\n[1] Checking API Health...")
    health = client.check_health()
    if 'error' in health:
        print(f"ERROR: {health['error']}")
        print("Make sure the server is running: python api_server.py")
        return
    print(f"Status: {health['status']}")
    print(f"Model Trained: {health['model_trained']}")
    
    # Get API info
    print("\n[2] API Information...")
    info = client.get_info()
    print(f"API Name: {info['name']}")
    print(f"Version: {info['version']}")
    print(f"Description: {info['description']}")
    
    # Get crime classes
    print("\n[3] Available Crime Types...")
    classes = client.get_classes()
    for crime_type in classes['classes']:
        print(f"  - {crime_type}")
    
    # Get feature importance
    print("\n[4] Feature Importance...")
    importance = client.get_feature_importance()
    for feature, score in sorted(importance['feature_importance'].items(), 
                                 key=lambda x: x[1], reverse=True):
        bar = "█" * int(score * 50)
        print(f"  {feature:25s}: {score:.4f} {bar}")
    
    # Single prediction - High Risk
    print("\n[5] Single Prediction - High Risk Scenario...")
    high_risk_features = {
        'hour': 2,
        'day_of_week': 6,
        'month': 8,
        'latitude': 40.75,
        'longitude': -73.95,
        'population_density': 45000,
        'unemployment_rate': 12.0,
        'avg_income': 25000,
        'police_station_distance': 4.5,
        'street_light_density': 10
    }
    
    result = client.predict(high_risk_features)
    if result.get('success'):
        print_prediction(result)
    else:
        print(f"Error: {result.get('error')}")
    
    # Single prediction - Low Risk
    print("\n[6] Single Prediction - Low Risk Scenario...")
    low_risk_features = {
        'hour': 14,
        'day_of_week': 2,
        'month': 3,
        'latitude': 40.78,
        'longitude': -73.92,
        'population_density': 15000,
        'unemployment_rate': 3.5,
        'avg_income': 120000,
        'police_station_distance': 0.5,
        'street_light_density': 80
    }
    
    result = client.predict(low_risk_features)
    if result.get('success'):
        print_prediction(result)
    else:
        print(f"Error: {result.get('error')}")
    
    # Batch prediction
    print("\n[7] Batch Prediction - Hotspot Analysis...")
    locations = [
        {
            'latitude': 40.71,
            'longitude': -73.99,
            'hour': 23,
            'population_density': 40000,
            'unemployment_rate': 10.0,
            'avg_income': 30000,
            'police_station_distance': 3.5,
            'street_light_density': 15
        },
        {
            'latitude': 40.75,
            'longitude': -73.95,
            'hour': 14,
            'population_density': 20000,
            'unemployment_rate': 4.0,
            'avg_income': 80000,
            'police_station_distance': 1.0,
            'street_light_density': 60
        },
        {
            'latitude': 40.78,
            'longitude': -73.92,
            'hour': 3,
            'population_density': 35000,
            'unemployment_rate': 11.0,
            'avg_income': 28000,
            'police_station_distance': 4.0,
            'street_light_density': 12
        }
    ]
    
    result = client.predict_batch(locations)
    if result.get('success'):
        print(f"\nPredictions for {result['count']} locations:")
        for i, pred in enumerate(result['predictions'], 1):
            loc = pred['location']
            print(f"\n  Location {i}: ({loc['latitude']:.4f}, {loc['longitude']:.4f})")
            print(f"    Crime: {pred['predicted_crime']}")
            print(f"    Confidence: {pred['confidence']:.2%}")
            print(f"    Risk: {pred['risk_level']}")
    else:
        print(f"Error: {result.get('error')}")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


def interactive_demo():
    """
    Interactive demo where user can input features.
    """
    print("=" * 60)
    print("INTERACTIVE CRIME PREDICTION")
    print("=" * 60)
    
    client = CrimePredictionClient()
    
    # Check if server is running
    health = client.check_health()
    if 'error' in health:
        print(f"ERROR: {health['error']}")
        return
    
    print("\nEnter location details for crime prediction:")
    
    try:
        features = {
            'hour': int(input("Hour (0-23): ")),
            'day_of_week': int(input("Day of week (0=Mon, 6=Sun): ")),
            'month': int(input("Month (1-12): ")),
            'latitude': float(input("Latitude (e.g., 40.75): ")),
            'longitude': float(input("Longitude (e.g., -73.95): ")),
            'population_density': float(input("Population density: ")),
            'unemployment_rate': float(input("Unemployment rate (%): ")),
            'avg_income': float(input("Average income: ")),
            'police_station_distance': float(input("Distance to police station (km): ")),
            'street_light_density': float(input("Street light density: "))
        }
        
        result = client.predict(features)
        if result.get('success'):
            print_prediction(result)
        else:
            print(f"Error: {result.get('error')}")
            
    except ValueError as e:
        print(f"Invalid input: {e}")
    except KeyboardInterrupt:
        print("\nExiting...")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        interactive_demo()
    else:
        demo()

