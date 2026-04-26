import urllib.request, json

print("=== MUMBAI CRIME PREDICTION TESTS ===\n")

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
    d = json.loads(resp.read())
    pred = d['predictions']
    print(f"{area} at {time}:")
    print(f"  Crime: {pred['crime_type']['predicted']} ({pred['crime_type']['confidence']:.0%})")
    print(f"  Risk: {pred['risk_level']['predicted']} ({pred['risk_level']['confidence']:.0%})")
    print(f"  Time Slot: {pred['risky_time']['predicted']}")
    print(f"  Risk Score: {d['risk_score']}/100")
    print(f"  Model Accuracy: {d['model_accuracy']}")
    print()
