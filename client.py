import requests

url = "http://127.0.0.1:5000/chat"
payload = {"query": "What is diabetes?", "max_tokens": 300}

resp = requests.post(url, json=payload)

print(resp.json())
