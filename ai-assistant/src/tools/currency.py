import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

FRANKFURTER_URL = "https://api.frankfurter.app/latest"


def _get(url, params, timeout=10):
    try:
        return requests.get(url, params=params, timeout=timeout)
    except requests.exceptions.SSLError:
        return requests.get(url, params=params, timeout=timeout, verify=False)

CURRENCY_NAMES = {
    "USD": "US Dollar", "EUR": "Euro", "GBP": "British Pound",
    "INR": "Indian Rupee", "JPY": "Japanese Yen", "AUD": "Australian Dollar",
    "CAD": "Canadian Dollar", "CHF": "Swiss Franc", "CNY": "Chinese Yuan",
    "SGD": "Singapore Dollar", "AED": "UAE Dirham", "MXN": "Mexican Peso",
    "BRL": "Brazilian Real", "KRW": "South Korean Won", "SEK": "Swedish Krona",
}


def convert_currency(amount: float = 1.0, from_currency: str = "USD", to_currency: str = "INR") -> dict:
    """
    Convert currency using Frankfurter API (completely free, no API key required).
    Covers 30+ currencies with live ECB rates.
    """
    from_currency = from_currency.upper().strip()
    to_currency = to_currency.upper().strip()

    try:
        resp = _get(FRANKFURTER_URL, params={"from": from_currency, "to": to_currency})

        if resp.status_code == 422:
            return {
                "error": f"Unsupported currency pair: {from_currency} → {to_currency}",
                "supported_currencies": list(CURRENCY_NAMES.keys()),
            }

        resp.raise_for_status()
        data = resp.json()

        rate = data["rates"].get(to_currency)
        if rate is None:
            return {"error": f"Currency '{to_currency}' not available", "from": from_currency}

        converted = round(amount * rate, 4)

        return {
            "from_currency": from_currency,
            "to_currency": to_currency,
            "from_name": CURRENCY_NAMES.get(from_currency, from_currency),
            "to_name": CURRENCY_NAMES.get(to_currency, to_currency),
            "amount": amount,
            "rate": round(rate, 6),
            "converted": converted,
            "date": data.get("date", "latest"),
            "source": "Frankfurter (European Central Bank rates, free, no API key)",
        }

    except requests.RequestException as e:
        return {"error": f"Network error: {str(e)}", "from": from_currency, "to": to_currency}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}


def get_all_rates(base: str = "USD") -> dict:
    """Fetch all available rates for a base currency."""
    try:
        resp = _get(FRANKFURTER_URL, params={"from": base.upper()})
        resp.raise_for_status()
        data = resp.json()
        return {
            "base": base.upper(),
            "date": data.get("date"),
            "rates": data.get("rates", {}),
            "source": "Frankfurter (ECB rates)",
        }
    except Exception as e:
        return {"error": str(e)}
