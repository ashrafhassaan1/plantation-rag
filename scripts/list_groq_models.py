"""List the models your Groq key can use. Prints model names only; the key is never printed.

  python scripts/list_groq_models.py
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8-sig")
key = os.environ.get("GROQ_API_KEY")
if not key:
    sys.exit("GROQ_API_KEY is not set. Put it in the .env file in the project folder.")
request = urllib.request.Request("https://api.groq.com/openai/v1/models",
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": "plantation-rag/1.0"})
with urllib.request.urlopen(request, timeout=30) as response:
    models = json.loads(response.read().decode("utf-8"))["data"]
for m in sorted(models, key=lambda m: m["id"]):
    print(m["id"], "" if m.get("active", True) else "(inactive)")
