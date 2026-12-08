import json
import requests

samples = json.load(open("samples.json"))
for true_label, signal in samples.items():
    r = requests.post("http://127.0.0.1:8000/predict", json={"signal": signal})
    out = r.json()
    print(f"true: {true_label:18} predicted: {out['prediction']:18} confidence: {out['confidence']}")