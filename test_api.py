import urllib.request
import json

print("[*] Testing /api/health...")
req = urllib.request.urlopen("http://127.0.0.1:5000/api/health")
health = json.loads(req.read().decode())
print("    Health:", health)

print("\n[*] Testing /api/samples...")
req = urllib.request.urlopen("http://127.0.0.1:5000/api/samples")
samples_data = json.loads(req.read().decode())
print(f"    Loaded {len(samples_data['samples'])} preset samples.")

# Pick Class 2 (PVC)
pvc_sample = next(s for s in samples_data["samples"] if s["classId"] == 2)
print(f"    Testing inference with sample: {pvc_sample['clinicalName']}")

payload = json.dumps({"signal": pvc_sample["signal"]}).encode('utf-8')
post_req = urllib.request.Request(
    "http://127.0.0.1:5000/api/predict",
    data=payload,
    headers={"Content-Type": "application/json"}
)
res = urllib.request.urlopen(post_req)
pred_result = json.loads(res.read().decode())

pred = pred_result["prediction"]
attr = pred_result["attribution"]
print(f"\n[+] Prediction: {pred['clinicalName']} (Confidence: {pred['confidencePercentage']}%)")
print(f"[+] Peak XAI Attribution: {attr['peakScore']:.3f} at {attr['peakTimeMs']} ms (Index {attr['peakIndex']})")
print(f"[+] Anomaly Window: {attr['anomalyWindowMs']['start']} ms to {attr['anomalyWindowMs']['end']} ms")
print(f"[+] Clinical Explanation: {pred_result['clinicalExplanation']}")

print("\n[*] Testing React Frontend on http://127.0.0.1:3000/...")
frontend_res = urllib.request.urlopen("http://127.0.0.1:3000/")
print(f"    Frontend HTTP Status: {frontend_res.status}, Length: {len(frontend_res.read())} bytes")
print("[+] Both servers are responding successfully!")

