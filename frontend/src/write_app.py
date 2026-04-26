with open('App.js', 'w') as f:
    f.write("""import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [features, setFeatures] = useState({
    hour: 22, day_of_week: 5, month: 8,
    latitude: 40.75, longitude: -73.95,
    population_density: 45000, unemployment_rate: 12,
    avg_income: 25000, police_station_distance: 4.5,
    street_light_density: 10, previous_crime_count: 7
  });
  const [result, setResult] = useState(null);

  const handleChange = (e) => {
    setFeatures({...features, [e.target.name]: parseFloat(e.target.value)});
  };

  const predict = async () => {
    try {
      const res = await axios.post("http://localhost:5000/predict", features);
      setResult(res.data.predictions);
    } catch (err) {
      alert("Error: " + err.message);
    }
  };

  return (
    <div className="app">
      <header>
        <h1>Crime Prediction AI</h1>
        <p>Multi-Model Intelligence System</p>
      </header>
      <main>
        <section className="inputs">
          <h2>Prediction Input</h2>
          <div className="grid">
            {Object.keys(features).map(k => (
              <div key={k} className="field">
                <label>{k.replace(/_/g, " ")}</label>
                <input type="number" name={k} value={features[k]} onChange={handleChange} />
              </div>
            ))}
          </div>
          <button onClick={predict}>Predict Crime</button>
        </section>
        {result && (
          <section className="results">
            <div className="card">
              <h3>Crime Type</h3>
              <div className="value blue">{result.crime_type.predicted_crime}</div>
              <p>{(result.crime_type.confidence * 100).toFixed(1)}% confidence</p>
            </div>
            <div className="card">
              <h3>Risk Level</h3>
              <div className="value red">{result.risk_level.risk_level}</div>
              <p>{(result.risk_level.confidence * 100).toFixed(1)}% confidence</p>
            </div>
            <div className="card">
              <h3>Risky Time</h3>
              <div className="value purple">{result.risky_time.risky_time_slot}</div>
              <p>{(result.risky_time.confidence * 100).toFixed(1)}% confidence</p>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
""")
print("App.js written successfully")
