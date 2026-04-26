"""
Flask API Server for Crime Prediction System
Provides REST API endpoints for crime prediction and analysis.
"""

from flask import Flask, request, jsonify
from crime_predictor import CrimePredictionSystem
from datetime import datetime
import json

app = Flask(__name__)

# Initialize crime prediction system
cps = CrimePredictionSystem()

# Train model on startup
print("Training Crime Prediction Model...")
cps.train()
print("Model training complete! Server ready.")


@app.route('/', methods=['GET'])
def home():
    """
    Home endpoint with API information.
    """
    return jsonify({
        'name': 'Crime Prediction API',
        'version': '1.0.0',
        'description': 'AI-powered crime prediction and hotspot analysis',
        'endpoints': {
            '/': 'API information (GET)',
            '/predict': 'Make crime prediction (POST)',
            '/predict/batch': 'Batch predictions for hotspots (POST)',
            '/features': 'Get feature importance (GET)',
            '/classes': 'Get crime type classes (GET)',
            '/health': 'Health check (GET)'
        },
        'status': 'online',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a single crime prediction.
    
    Request Body:
        JSON object with features:
        - hour: int (0-23)
        - day_of_week: int (0-6)
        - month: int (1-12)
        - latitude: float
        - longitude: float
        - population_density: float
        - unemployment_rate: float
        - avg_income: float
        - police_station_distance: float
        - street_light_density: float
    
    Returns:
        JSON with prediction results
    """
    try:
        data = request.get_json(silent=True)
        
        if data is None:
            return jsonify({'error': 'No data provided'}), 400
            
        result = cps.predict(data)
        return jsonify({
            'success': True,
            'prediction': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Make batch predictions for multiple locations.
    
    Request Body:
        JSON object with 'locations' array
    
    Returns:
        JSON with array of predictions
    """
    try:
        data = request.get_json()
        
        if not data or 'locations' not in data:
            return jsonify({'error': 'No locations provided'}), 400
            
        locations = data['locations']
        results = cps.predict_hotspot(locations)
        
        return jsonify({
            'success': True,
            'predictions': results,
            'count': len(results)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/features', methods=['GET'])
def get_features():
    """
    Get feature importance from the model.
    
    Returns:
        JSON with feature importance scores
    """
    try:
        importance = cps.get_feature_importance()
        return jsonify({
            'success': True,
            'feature_importance': importance,
            'features': cps.feature_columns
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/classes', methods=['GET'])
def get_classes():
    """
    Get list of crime type classes.
    
    Returns:
        JSON with crime type classes
    """
    return jsonify({
        'success': True,
        'classes': list(cps.label_encoder.classes_)
    })


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.
    
    Returns:
        JSON with server status
    """
    return jsonify({
        'status': 'healthy',
        'model_trained': cps.is_trained,
        'timestamp': datetime.now().isoformat()
    })


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': ['/', '/predict', '/predict/batch', '/features', '/classes', '/health']
    }), 404


if __name__ == '__main__':
    print("\nStarting Crime Prediction API Server...")
    print("API Endpoints:")
    print("  GET  /           - API Information")
    print("  POST /predict    - Single Prediction")
    print("  POST /predict/batch - Batch Predictions")
    print("  GET  /features   - Feature Importance")
    print("  GET  /classes    - Crime Classes")
    print("  GET  /health     - Health Check")
    print("\nServer running on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)

