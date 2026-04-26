with open('App.js', 'w') as f:
    f.write("""import React, { useState, useEffect } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [area, setArea] = useState("Downtown");
  const [date, setDate] = useState(new Date().toISOString().split("T")[0]);
  const [time, setTime] = useState(new Date().toTimeString().slice(0, 5));
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [areas, setAreas] = useState([]);

  useEffect(() => {
    axios.get("/areas").then(res => {
      if (res.data.success) setAreas(res.data.areas);
    });
  }, []);

  const predict = async () => {
    setLoading(true);
    try {
      const res = await axios.post("/predict", { area, date, time });
      setResult(res.data);
    } catch (err) {
      alert("Error: " + err.message);
    }
    setLoading(false);
  };

  const riskColor = (r) => {
    if (r === "HIGH") return "#ef4444";
    if (r === "MEDIUM") return "#f59e0b";
    return "#10b981";
  };

  return (
    <div className="app">
      <div className="container">
        <header className="header">
          <h1>Crime Prediction AI</h1>
          <p>Smart Crime Analysis System</p>
        </header>

        <div className="input-card">
          <h2>Enter Details</h2>
          
          <div className="input-group">
            <label>Area</label>
            <select value={area} onChange={e => setArea(e.target.value)}>
              {areas.map(a => (
                <option key={a.name} value={a.name}>{a.name}</option>
              ))}
            </select>
            <small>{areas.find(a => a.name === area)?.description || ""}</small>
          </div>

          <div className="input-group">
            <label>Date</label>
            <input type="date" value={date} onChange={e => setDate(e.target.value)} />
          </div>

          <div className="input-group">
            <label>Time</label>
            <input type="time" value={time} onChange={e => setTime(e.target.value)} />
          </div>

          <button onClick={predict} disabled={loading} className="predict-btn">
            {loading ? <span className="spinner"></span> : "Predict Crime"}
          </button>
        </div>

        {result && result.success && (
          <div className="results fade-in">
            <div className="result-card">
              <div className="result-label">Predicted Crime Type</div>
              <div className="result-value blue">{result.predictions.crime_type.predicted}</div>
              <div className="result-confidence">{(result.predictions.crime_type.confidence * 100).toFixed(0)}% confidence</div>
              <div className="prob-bars">
                {Object.entries(result.predictions.crime_type.probabilities)
                  .sort((a,b) => b[1] - a[1])
                  .map(([k,v]) => (
                    <div key={k} className="prob-row">
                      <span>{k}</span>
                      <div className="prob-bar"><div style={{width: v*100 + "%"}}></div>
                      <span>{(v*100).toFixed(0)}%</span>
                    </div>
                  ))}
              </div>

            <div className="result-card">
              <div className="result-label">Risk Level</div>
              <div className="result-value" style={{color: riskColor(result.predictions.risk_level.predicted)}}>
                {result.predictions.risk_level.predicted}
              </div>
              <div className="result-confidence">{(result.predictions.risk_level.confidence * 100).toFixed(0)}% confidence</div>
              <div className="prob-bars">
                {Object.entries(result.predictions.risk_level.probabilities)
                  .sort((a,b) => b[1] - a[1])
                  .map(([k,v]) => (
                    <div key={k} className="prob-row">
                      <span>{k}</span>
                      <div className="prob-bar"><div style={{width: v*100 + "%", background: riskColor(k)}}></div>
                      <span>{(v*100).toFixed(0)}%</span>
                    </div>
                  ))}
              </div>

            <div className="result-card">
              <div className="result-label">Risky Time Slot</div>
              <div className="result-value purple">{result.predictions.risky_time.predicted}</div>
              <div className="result-confidence">{(result.predictions.risky_time.confidence * 100).toFixed(0)}% confidence</div>
              <div className="prob-bars">
                {Object.entries(result.predictions.risky_time.probabilities)
                  .sort((a,b) => b[1] - a[1])
                  .map(([k,v]) => (
                    <div key={k} className="prob-row">
                      <span>{k}</span>
                      <div className="prob-bar"><div style={{width: v*100 + "%"}}></div>
                      <span>{(v*100).toFixed(0)}%</span>
                    </div>
                  ))}
              </div>
          </div>
        )}

        {result && result.success && (
          <div className="derived-features fade-in">
            <h3>Auto-Generated Features</h3>
            <div className="feature-grid">
              <div className="feature-item"><span>Hour</span><strong>{result.derived_features.hour}</strong></div>
              <div className="feature-item"><span>Day</span><strong>{["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][result.derived_features.day_of_week]}</strong></div>
              <div className="feature-item"><span>Month</span><strong>{result.derived_features.month}</strong></div>
              <div className="feature-item"><span>Population</span><strong>{result.derived_features.population_density.toLocaleString()}</strong></div>
              <div className="feature-item"><span>Unemployment</span><strong>{result.derived_features.unemployment_rate}%</strong></div>
              <div className="feature-item"><span>Police Dist</span><strong>{result.derived_features.police_station_distance}km</strong></div>
              <div className="feature-item"><span>Prev Crimes</span><strong>{result.derived_features.previous_crimes}</strong></div>
              <div className="feature-item"><span>Risk Score</span><strong>{result.risk_score}/100</strong></div>
          </div>
        )}
      </div>
  );
}

export default App;
""")
print("App.js written successfully")
