import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

GEOCODE_URL = "https://nominatim.openstreetmap.org/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _get(url, params, headers=None, timeout=10):
    """requests.get with automatic SSL fallback for corporate proxies."""
    try:
        return requests.get(url, params=params, headers=headers, timeout=timeout)
    except requests.exceptions.SSLError:
        return requests.get(url, params=params, headers=headers, timeout=timeout, verify=False)

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Icy fog", 51: "Light drizzle", 53: "Moderate drizzle",
    55: "Dense drizzle", 61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snowfall", 73: "Moderate snowfall", 75: "Heavy snowfall",
    80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}


def get_weather(city: str = "New York") -> dict:
    """
    Fetch current weather for a city using Open-Meteo (completely free, no API key).
    Uses Nominatim for geocoding (also free).
    """
    try:
        geo_resp = _get(
            GEOCODE_URL,
            params={"q": city, "format": "json", "limit": 1},
            headers={"User-Agent": "acme-ai-assistant/1.0"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        if not geo_data:
            return {"error": f"City '{city}' not found", "city": city}

        lat = float(geo_data[0]["lat"])
        lon = float(geo_data[0]["lon"])
        display_name = geo_data[0].get("display_name", city)

        weather_resp = _get(
            WEATHER_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": [
                    "temperature_2m",
                    "apparent_temperature",
                    "relative_humidity_2m",
                    "wind_speed_10m",
                    "weather_code",
                    "precipitation",
                ],
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "timezone": "auto",
            },
        )
        weather_resp.raise_for_status()
        data = weather_resp.json()
        current = data.get("current", {})
        code = current.get("weather_code", 0)

        return {
            "city": display_name.split(",")[0],
            "full_location": display_name,
            "temperature_c": current.get("temperature_2m"),
            "feels_like_c": current.get("apparent_temperature"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "wind_kmh": current.get("wind_speed_10m"),
            "precipitation_mm": current.get("precipitation"),
            "condition": WMO_CODES.get(code, "Unknown"),
            "weather_code": code,
            "timezone": data.get("timezone", ""),
            "source": "Open-Meteo (free, no API key required)",
        }

    except requests.RequestException as e:
        return {"error": f"Network error: {str(e)}", "city": city}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}", "city": city}
