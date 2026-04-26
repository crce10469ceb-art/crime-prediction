"""
Unit Tests for Crime Prediction System
"""

import unittest
import numpy as np
from crime_predictor import CrimePredictionSystem


class TestCrimePredictionSystem(unittest.TestCase):
    """
    Test cases for the Crime Prediction System.
    """
    
    def setUp(self):
        """
        Set up test fixtures.
        """
        self.cps = CrimePredictionSystem()
        self.sample_data = self.cps.generate_sample_data(1000)
        
    def test_data_generation(self):
        """
        Test that sample data is generated correctly.
        """
        df = self.cps.generate_sample_data(500)
        
        self.assertEqual(len(df), 500)
        self.assertIn('crime_type', df.columns)
        self.assertIn('hour', df.columns)
        self.assertIn('latitude', df.columns)
        
        # Check ranges
        self.assertTrue(df['hour'].between(0, 23).all())
        self.assertTrue(df['day_of_week'].between(0, 6).all())
        self.assertTrue(df['month'].between(1, 12).all())
        
    def test_model_training(self):
        """
        Test model training.
        """
        accuracy = self.cps.train(self.sample_data)
        
        self.assertTrue(self.cps.is_trained)
        self.assertGreater(accuracy, 0.5)  # Should be better than random
        self.assertLessEqual(accuracy, 1.0)
        
    def test_prediction(self):
        """
        Test single prediction.
        """
        self.cps.train(self.sample_data)
        
        features = {
            'hour': 14,
            'day_of_week': 2,
            'latitude': 40.75,
            'longitude': -73.95,
            'population_density': 20000,
            'unemployment_rate': 5.0,
            'avg_income': 60000,
            'police_station_distance': 2.0,
            'street_light_density': 50
        }
        
        result = self.cps.predict(features)
        
        self.assertIn('predicted_crime', result)
        self.assertIn('confidence', result)
        self.assertIn('risk_level', result)
        self.assertIn('all_probabilities', result)
        
        self.assertIn(result['predicted_crime'], self.cps.label_encoder.classes_)
        self.assertGreaterEqual(result['confidence'], 0)
        self.assertLessEqual(result['confidence'], 1)
        self.assertIn(result['risk_level'], ['HIGH', 'MEDIUM', 'LOW'])
        
    def test_feature_importance(self):
        """
        Test feature importance extraction.
        """
        self.cps.train(self.sample_data)
        
        importance = self.cps.get_feature_importance()
        
        self.assertEqual(len(importance), len(self.cps.feature_columns))
        
        # Check all features are present
        for feature in self.cps.feature_columns:
            self.assertIn(feature, importance)
            
        # Check values sum to approximately 1
        total = sum(importance.values())
        self.assertAlmostEqual(total, 1.0, places=1)
        
    def test_hotspot_prediction(self):
        """
        Test batch hotspot prediction.
        """
        self.cps.train(self.sample_data)
        
        locations = [
            {'latitude': 40.71, 'longitude': -73.99, 'hour': 23},
            {'latitude': 40.75, 'longitude': -73.95, 'hour': 14},
            {'latitude': 40.78, 'longitude': -73.92, 'hour': 3}
        ]
        
        results = self.cps.predict_hotspot(locations)
        
        self.assertEqual(len(results), 3)
        
        for result in results:
            self.assertIn('predicted_crime', result)
            self.assertIn('location', result)
            self.assertIn('latitude', result['location'])
            self.assertIn('longitude', result['location'])
            
    def test_risk_levels(self):
        """
        Test risk level classification.
        """
        self.cps.train(self.sample_data)
        
        # Test high risk scenario
        high_risk = {
            'hour': 2,
            'population_density': 45000,
            'unemployment_rate': 12.0,
            'avg_income': 25000,
            'police_station_distance': 4.5,
            'street_light_density': 10
        }
        
        result = self.cps.predict(high_risk)
        self.assertEqual(result['risk_level'], 'HIGH')
        
        # Test low risk scenario
        low_risk = {
            'hour': 14,
            'population_density': 15000,
            'unemployment_rate': 3.5,
            'avg_income': 120000,
            'police_station_distance': 0.5,
            'street_light_density': 80
        }
        
        result = self.cps.predict(low_risk)
        self.assertEqual(result['risk_level'], 'LOW')
        
    def test_invalid_prediction(self):
        """
        Test prediction without training.
        """
        cps_untrained = CrimePredictionSystem()
        
        with self.assertRaises(ValueError):
            cps_untrained.predict({'hour': 12})
            
    def test_model_save(self):
        """
        Test model metadata saving.
        """
        import os
        
        self.cps.train(self.sample_data)
        
        test_path = 'test_model.json'
        self.cps.save_model(test_path)
        
        self.assertTrue(os.path.exists(test_path))
        
        # Clean up
        if os.path.exists(test_path):
            os.remove(test_path)


class TestAPIEndpoints(unittest.TestCase):
    """
    Test Flask API endpoints.
    """
    
    def setUp(self):
        """
        Set up test client.
        """
        from api_server import app
        self.app = app.test_client()
        self.app.testing = True
        
    def test_home_endpoint(self):
        """
        Test home endpoint.
        """
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertEqual(data['name'], 'Crime Prediction API')
        self.assertIn('endpoints', data)
        
    def test_health_endpoint(self):
        """
        Test health check endpoint.
        """
        response = self.app.get('/health')
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertEqual(data['status'], 'healthy')
        self.assertTrue(data['model_trained'])
        
    def test_classes_endpoint(self):
        """
        Test classes endpoint.
        """
        response = self.app.get('/classes')
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertIsInstance(data['classes'], list)
        self.assertGreater(len(data['classes']), 0)
        
    def test_predict_endpoint(self):
        """
        Test prediction endpoint.
        """
        payload = {
            'hour': 14,
            'day_of_week': 2,
            'latitude': 40.75,
            'longitude': -73.95,
            'population_density': 20000,
            'unemployment_rate': 5.0,
            'avg_income': 60000,
            'police_station_distance': 2.0,
            'street_light_density': 50
        }
        
        response = self.app.post('/predict', 
                                json=payload,
                                content_type='application/json')
        
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertIn('prediction', data)
        
    def test_predict_endpoint_no_data(self):
        """
        Test prediction endpoint with no data.
        """
        response = self.app.post('/predict')
        
        self.assertEqual(response.status_code, 400)
        
    def test_batch_predict_endpoint(self):
        """
        Test batch prediction endpoint.
        """
        payload = {
            'locations': [
                {'latitude': 40.71, 'longitude': -73.99, 'hour': 23},
                {'latitude': 40.75, 'longitude': -73.95, 'hour': 14}
            ]
        }
        
        response = self.app.post('/predict/batch',
                                json=payload,
                                content_type='application/json')
        
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['count'], 2)
        
    def test_batch_predict_no_locations(self):
        """
        Test batch prediction without locations.
        """
        response = self.app.post('/predict/batch',
                                json={},
                                content_type='application/json')
        
        self.assertEqual(response.status_code, 400)
        
    def test_features_endpoint(self):
        """
        Test features endpoint.
        """
        response = self.app.get('/features')
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertIn('feature_importance', data)
        self.assertIn('features', data)
        
    def test_404(self):
        """
        Test 404 error handling.
        """
        response = self.app.get('/nonexistent')
        self.assertEqual(response.status_code, 404)


def run_tests():
    """
    Run all tests.
    """
    print("=" * 60)
    print("RUNNING CRIME PREDICTION SYSTEM TESTS")
    print("=" * 60)
    
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestCrimePredictionSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIEndpoints))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")
    print("=" * 60)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    run_tests()

