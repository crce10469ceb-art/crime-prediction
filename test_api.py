import urllib.request, json

# Test accuracy endpoint
print("=== MODEL ACCURACY ===")
resp = urllib.request.urlopen('http://localhost:5002/accuracy')
data = json.loads(resp.read())
print(f"Overall Accuracy: {data['accuracy']}")
print(f"Total Samples: {data['samples']}")
print(f"Test Size: {data['test_size']}")
print("\nPer-Class Metrics:")
for cls, metrics in data['classification_report'].items():
    print(f"  {cls:20s}: Precision={metrics['precision']:.1%}, Recall={metrics['recall']:.1%}, F1={metrics['f1']:.1%}")

# Test prediction
print("\n=== PREDICTION TESTS ===")
tests = [
    ('Kurla', '23:00'),
    ('Juhu', '14:00'),
    ('Byculla', '02:00'),
    ('Bandra West', '22:00'),
]

for area, time in tests:
    req = urllib.request.Request(
        'http://localhost:5002/predict',
        data=json.dumps({'area': area, 'time': time}).encode(),
        headers={'Content-Type': 'application/json'}
    )
    resp = urllib.request.urlopen(req)
    data = json.loads(resp.read())
    pred = data['predictions']
    print(f"\n{area} at {time}:")
    print(f"  Crime: {pred['crime_type']['predicted']}")
    print(f"  Risk: {pred['risk_level']['predicted']} ({pred['risk_level']['score']}/100)")
    print(f"  Prev Crimes: {data['area_info']['prev_crimes']}")
