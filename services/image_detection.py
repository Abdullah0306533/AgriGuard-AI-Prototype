"""Vision-model integration for wheat disease detection from image bytes."""

import base64

import requests
from requests.adapters import HTTPAdapter

PLANT_ID_API_KEY = "dp0jiGakkf85zUTBSxFfGoBVFinGgDhAIP8bV7azSn50OdozNw"
PLANT_ID_URL = "https://api.plant.id/v3/identification"
_SESSION = requests.Session()
_SESSION.mount("https://", HTTPAdapter(pool_connections=10, pool_maxsize=10))
_SESSION.mount("http://", HTTPAdapter(pool_connections=10, pool_maxsize=10))


def diagnose_images(image_bytes: bytes | None) -> str:
    """Ask Plant.id's health assessment API to identify the visible plant disease."""
    if image_bytes is None:
        return "Unknown"

    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "images": [image_b64],
        "health": "only",
    }
    headers = {
        "Api-Key": PLANT_ID_API_KEY,
        "Content-Type": "application/json",
    }

    response = _SESSION.post(PLANT_ID_URL, json=payload, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()
    suggestions = data.get("result", {}).get("disease", {}).get("suggestions", [])
    if not suggestions:
        return "Unknown"
    print(suggestions)
    return suggestions[0]["name"]
