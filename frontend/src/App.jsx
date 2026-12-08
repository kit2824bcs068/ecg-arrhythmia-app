import { useEffect, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, BarChart, Bar } from 'recharts';
import axios from 'axios';
import './App.css';

const API = 'http://127.0.0.1:8000';

export default function App() {
  const [samples, setSamples] = useState({});
  const [selected, setSelected] = useState('');
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState('');

  const loadHistory = () =>
    axios.get(`${API}/history`).then((r) => setHistory(r.data)).catch(() => {});

  useEffect(() => {
    fetch('/samples.json')
      .then((r) => r.json())
      .then((data) => {
        setSamples(data);
        setSelected(Object.keys(data)[0]);
      })
      .catch(() => setError('Could not load samples.json'));
    loadHistory();
  }, []);

  const signal = samples[selected] || [];
  const chartData = signal.map((v, i) => ({ i, v }));

  const predict = async () => {
    setError('');
    try {
      const r = await axios.post(`${API}/predict`, { signal });
      setResult(r.data);
      loadHistory();
    } catch {
      setError('Prediction failed. Is the API running?');
    }
  };

  const probData = result
    ? Object.entries(result.probabilities).map(([name, p]) => ({ name, p }))
    : [];

  return (
    <div className="wrap">
      <h1>ECG Arrhythmia Detector</h1>
      <p className="note">Educational project. Not a medical diagnostic tool.</p>

      <div className="card">
        <label>Choose a sample heartbeat: </label>
        <select value={selected} onChange={(e) => { setSelected(e.target.value); setResult(null); }}>
          {Object.keys(samples).map((k) => <option key={k}>{k}</option>)}
        </select>
        <div style={{ height: 220 }}>
          <ResponsiveContainer>
            <LineChart data={chartData}>
              <XAxis dataKey="i" />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="v" dot={false} stroke="#2563eb" />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <button onClick={predict}>Predict</button>
        {error && <p className="error">{error}</p>}
      </div>

      {result && (
        <div className="card">
          <h2>{result.prediction} <small>({(result.confidence * 100).toFixed(1)}% confidence)</small></h2>
          <div style={{ height: 200 }}>
            <ResponsiveContainer>
              <BarChart data={probData}>
                <XAxis dataKey="name" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Bar dataKey="p" fill="#16a34a" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="card">
        <h2>Prediction history</h2>
        <table>
          <thead><tr><th>ID</th><th>Class</th><th>Confidence</th><th>Time</th></tr></thead>
          <tbody>
            {history.map((h) => (
              <tr key={h.id}>
                <td>{h.id}</td>
                <td>{h.prediction}</td>
                <td>{(h.confidence * 100).toFixed(1)}%</td>
                <td>{new Date(h.created_at).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}