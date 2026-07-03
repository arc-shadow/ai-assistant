import re
from src.tools.weather import get_weather
from src.tools.currency import convert_currency


WEATHER_KEYWORDS = {
    "weather", "temperature", "temp", "forecast", "rain", "sunny",
    "cloudy", "climate", "humidity", "wind", "precipitation", "hot", "cold",
    "celsius", "fahrenheit", "degrees",
}

CURRENCY_KEYWORDS = {
    "currency", "exchange", "rate", "convert", "conversion", "forex",
    "usd", "inr", "eur", "gbp", "jpy", "aud", "cad", "chf", "cny",
    "dollar", "rupee", "euro", "pound", "yen", "yuan",
}

CITY_PATTERN = re.compile(
    r"(?:in|at|for|of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)|"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+weather",
)

AMOUNT_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Z]{3})\s+(?:to|in)\s+([A-Z]{3})", re.IGNORECASE)
CURRENCY_PAIR_PATTERN = re.compile(r"([A-Z]{3})\s+to\s+([A-Z]{3})", re.IGNORECASE)


def detect_tool(query: str) -> str | None:
    """
    Returns 'weather', 'currency', or None.
    Pure keyword + pattern matching — no LLM call needed.
    Fast and deterministic.
    """
    q_lower = query.lower()
    q_words = set(re.findall(r"\w+", q_lower))

    if q_words & WEATHER_KEYWORDS:
        return "weather"
    if q_words & CURRENCY_KEYWORDS:
        return "currency"
    return None


def extract_city(query: str) -> str:
    """Extract city name from query, defaulting to New York."""
    match = CITY_PATTERN.search(query)
    if match:
        city = match.group(1) or match.group(2)
        if city:
            return city.strip()
    words = query.split()
    for i, w in enumerate(words):
        if w.lower() in ("in", "at", "for") and i + 1 < len(words):
            candidate = words[i + 1].rstrip("?.,!")
            if candidate[0].isupper():
                return candidate
    return "New York"


def extract_currency_params(query: str) -> tuple[float, str, str]:
    """Extract amount, from_currency, to_currency from query."""
    amount_match = AMOUNT_PATTERN.search(query)
    if amount_match:
        return float(amount_match.group(1)), amount_match.group(2).upper(), amount_match.group(3).upper()

    pair_match = CURRENCY_PAIR_PATTERN.search(query)
    if pair_match:
        return 1.0, pair_match.group(1).upper(), pair_match.group(2).upper()

    q_upper = query.upper()
    found = [c for c in ["USD", "EUR", "GBP", "INR", "JPY", "AUD", "CAD", "CHF", "CNY", "SGD", "AED"]
             if c in q_upper]
    if len(found) >= 2:
        return 1.0, found[0], found[1]
    if len(found) == 1:
        return 1.0, found[0], "INR" if found[0] != "INR" else "USD"

    if "dollar" in query.lower():
        return 1.0, "USD", "INR"
    if "rupee" in query.lower():
        return 1.0, "INR", "USD"
    return 1.0, "USD", "INR"


def call_tool(query: str) -> dict:
    """
    Detect and execute the appropriate tool. Returns a dict with keys:
      tool_name, tool_input, tool_output, success
    """
    tool = detect_tool(query)

    if tool == "weather":
        city = extract_city(query)
        output = get_weather(city)
        return {
            "tool_name": "WeatherAPI",
            "tool_input": {"city": city},
            "tool_output": output,
            "success": "error" not in output,
        }

    if tool == "currency":
        amount, frm, to = extract_currency_params(query)
        output = convert_currency(amount, frm, to)
        return {
            "tool_name": "CurrencyAPI",
            "tool_input": {"amount": amount, "from": frm, "to": to},
            "tool_output": output,
            "success": "error" not in output,
        }

    return {
        "tool_name": None,
        "tool_input": {},
        "tool_output": {},
        "success": False,
    }
