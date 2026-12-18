"""Which models can my Groq key use?   python -m src.agents.list_groq_models"""
import os

import requests
from dotenv import load_dotenv

load_dotenv()
r = requests.get("https://api.groq.com/openai/v1/models", timeout=30,
                 headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"})
print("HTTP", r.status_code)
if r.ok:
    for m in sorted(x["id"] for x in r.json().get("data", [])):
        print(" ", m)
else:
    print(r.text[:300])
