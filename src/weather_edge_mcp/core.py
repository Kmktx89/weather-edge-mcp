"""Core weather signal logic shared by MCP and web transports."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

NWS_BASE = "https://api.weather.gov"
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
AVIATION_WEATHER_BASE = "https://aviationweather.gov/api/data/metar"
CACHE_TTL = 300
# Liquidity gate: a verdict is only assigned to markets with a real two-sided
# quote. Penny one-sided quotes (bid=0, ask=0.01) are the dominant source of
# fabricated "edge" and must not be flagged as tradeable.
MIN_VOLUME = 100
MAX_SPREAD = 0.10


@dataclass(frozen=True)
class CityConfig:
    key: str
    label: str
    station: str
    metar_station: str
    nws_office: str
    nws_grid_x: int
    nws_grid_y: int
    kalshi_series: str
    sigma: float
    forecast_bias: float


# NWS forecast grid (nws_office, nws_grid_x, nws_grid_y) MUST resolve to the same
# point as the Kalshi settlement station (metar_station). Verified 2026-05-25 via
# api.weather.gov/points/<station lat,lon>. The prior grids were mislocated 13-77 km
# from their settlement stations (Miami was in the Everglades, Chicago on the cool
# lakefront, LA inland Downtown) — the dominant source of phantom forecast "edge".
# Biases were reset to 0.0 after the grid fix (old values were tuned to the wrong grids).
# sigma/bias calibrated 2026-05-25 to Kalshi market-implied dispersion (1-day sample, not a
# forecast-error backtest), in two passes after observing residual phantom tail edges:
# NYC sigma 3.0->2.0 (center matched market mode; tightened to the book's ~1.9 dispersion).
# LA sigma 3.5->1.8 + bias 0->+2.5 (corrected LAX grid ran ~2.6F cool vs market mean 66.6
# and prior-day realized 69-70F; +2.5 recenters to the market, 1.8 matches its tight spread).
# Re-validate sigma/bias against realized settlement history when a multi-day sample exists.
CITIES: dict[str, CityConfig] = {
    "nyc": CityConfig("nyc", "New York City", "Central Park", "KNYC", "OKX", 34, 45, "KXHIGHNY", 2.0, 0.0),
    "chicago": CityConfig("chicago", "Chicago", "Midway", "KMDW", "LOT", 72, 69, "KXHIGHCHI", 3.0, 0.0),
    "denver": CityConfig("denver", "Denver", "Denver", "KDEN", "BOU", 75, 66, "KXHIGHDEN", 4.0, 0.0),
    "miami": CityConfig("miami", "Miami", "MIA Airport", "KMIA", "MFL", 106, 51, "KXHIGHMIA", 3.5, 0.0),
    "la": CityConfig("la", "Los Angeles", "Los Angeles (LAX)", "KLAX", "LOX", 148, 41, "KXHIGHLAX", 1.8, 2.5),
}

# City-local timezones — used to decide which event is "today" (settling, high
# already realizing) versus strictly future. UTC would misclassify in the evening.
_CITY_TZ: dict[str, str] = {
    "nyc": "America/New_York",
    "chicago": "America/Chicago",
    "denver": "America/Denver",
    "miami": "America/New_York",
    "la": "America/Los_Angeles",
}

_cache: dict[str, dict[str, Any]] = {}


def list_supported_cities() -> list[str]:
    return list(CITIES.keys())


def get_city(city: str) -> CityConfig:
    key = city.lower().strip()
    if key not in CITIES:
        raise ValueError(f"Unknown city '{city}'. Valid: {', '.join(CITIES.keys())}")
    return CITIES[key]


def get_cached(key: str) -> Any | None:
    entry = _cache.get(key)
    if entry and time.time() - entry["ts"] < CACHE_TTL:
        return entry["data"]
    return None


def set_cached(key: str, data: Any) -> None:
    _cache[key] = {"data": data, "ts": time.time()}


def ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def compute_probability(
    nws_high: float,
    low_f: int | None,
    high_f: int | None,
    is_over: bool,
    is_under: bool,
    *,
    sigma: float,
    forecast_bias: float,
) -> float:
    adjusted = nws_high + forecast_bias
    if is_over and low_f is not None:
        return 1 - ncdf((low_f - 0.5 - adjusted) / sigma)
    if is_under and high_f is not None:
        return ncdf((high_f + 0.5 - adjusted) / sigma)
    if low_f is not None and high_f is not None:
        return ncdf((high_f + 0.5 - adjusted) / sigma) - ncdf((low_f - 0.5 - adjusted) / sigma)
    return 0.0


def parse_event_date(ticker: str) -> str | None:
    """Extract the settlement date (ISO) from a Kalshi event/market ticker.

    e.g. 'KXHIGHNY-26MAY26' or 'KXHIGHNY-26MAY26-T84' -> '2026-05-26'.
    """
    match = re.search(r"(\d{2}[A-Za-z]{3}\d{2})", ticker)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%y%b%d").date().isoformat()
    except ValueError:
        return None


def score_market(market: dict[str, Any], forecast_high: float, cfg: CityConfig) -> dict[str, Any] | None:
    """Score one Kalshi market against a forecast high. Returns None if unpriceable.

    Applies a liquidity gate: a verdict is assigned only to markets with a real
    two-sided quote (bid > 0, ask > 0), a spread within MAX_SPREAD, and volume at
    or above MIN_VOLUME. One-sided penny quotes get tradeable=False and no verdict.
    """
    subtitle = market.get("subtitle", market.get("yes_sub_title", ""))
    yes_bid = float(market.get("yes_bid_dollars", 0) or 0)
    yes_ask = float(market.get("yes_ask_dollars", 0) or 0)
    volume = float(market.get("volume_fp", market.get("volume", 0)) or 0)

    is_over = "or above" in subtitle.lower() or "greater" in market.get("strike_type", "")
    is_under = "or below" in subtitle.lower()
    low_f = high_f = None
    nums = re.findall(r"(\d+)", subtitle)
    if is_over and nums:
        low_f = int(nums[0])
    elif is_under and nums:
        high_f = int(nums[0])
    elif len(nums) >= 2:
        low_f, high_f = int(nums[0]), int(nums[1])

    nws_prob = compute_probability(
        forecast_high,
        low_f,
        high_f,
        is_over,
        is_under,
        sigma=cfg.sigma,
        forecast_bias=cfg.forecast_bias,
    )
    mid_price = (yes_bid + yes_ask) / 2 if yes_ask > 0 else yes_bid
    if mid_price <= 0:
        return None

    edge = nws_prob - mid_price
    fee = 0.07 * mid_price * (1 - mid_price)
    net_ev = nws_prob * (1 - yes_ask) - (1 - nws_prob) * yes_ask - fee if yes_ask > 0 else 0

    spread = yes_ask - yes_bid
    tradeable = yes_bid > 0 and yes_ask > 0 and spread <= MAX_SPREAD and volume >= MIN_VOLUME
    if tradeable:
        verdict = "STRONG" if net_ev > 0.05 else ("GOOD" if net_ev > 0.02 else ("MARGINAL" if net_ev > 0 else ""))
    else:
        verdict = ""

    return {
        "ticker": market.get("ticker", ""),
        "bucket": subtitle,
        "nws_high": forecast_high,
        "nws_prob": round(nws_prob * 100, 1),
        "market_price": round(mid_price * 100, 1),
        "edge": round(edge * 100, 1),
        "net_ev_cents": round(net_ev * 100, 1),
        "volume": int(volume),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "tradeable": tradeable,
        "verdict": verdict,
    }


def build_event_signals(
    markets: list[dict[str, Any]],
    forecasts: dict[str, dict[str, Any]],
    cfg: CityConfig,
    today: date,
) -> list[dict[str, Any]]:
    """Group markets by settlement event and score each future event against its
    own forecast day.

    Events settling today or earlier are excluded (the high is already realized,
    so forecast-vs-market "edge" is noise). Events without a matching forecast day
    (beyond the NWS horizon) are excluded. Returned blocks are sorted by date.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for market in markets:
        event_date = parse_event_date(market.get("event_ticker", ""))
        if not event_date or event_date not in forecasts:
            continue
        if date.fromisoformat(event_date) <= today:
            continue
        grouped.setdefault(event_date, []).append(market)

    blocks: list[dict[str, Any]] = []
    for event_date in sorted(grouped):
        forecast = forecasts[event_date]
        signals = [
            signal
            for signal in (score_market(market, forecast["high_f"], cfg) for market in grouped[event_date])
            if signal
        ]
        signals.sort(key=lambda signal: signal["net_ev_cents"], reverse=True)
        blocks.append(
            {
                "event_ticker": grouped[event_date][0].get("event_ticker", ""),
                "date": event_date,
                "forecast": forecast,
                "signals": signals,
            }
        )
    return blocks


async def fetch_nws_forecasts(city_key: str) -> dict[str, dict[str, Any]]:
    """Fetch all daytime forecast periods, keyed by ISO date.

    Each Kalshi event must be scored against the forecast for its own settlement
    day — so we need every available day, not just the soonest one.
    """
    cached = get_cached(f"nws_all_{city_key}")
    if cached:
        return cached
    cfg = CITIES[city_key]
    url = f"{NWS_BASE}/gridpoints/{cfg.nws_office}/{cfg.nws_grid_x},{cfg.nws_grid_y}/forecast"
    forecasts: dict[str, dict[str, Any]] = {}
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(url, headers={"User-Agent": "weather-edge-mcp"})
            if resp.status_code != 200:
                return {}
            for period in resp.json().get("properties", {}).get("periods", []):
                if period["isDaytime"]:
                    day = period["startTime"][:10]
                    forecasts[day] = {
                        "high_f": period["temperature"],
                        "date": day,
                        "forecast": period["shortForecast"],
                    }
        except Exception:
            return {}
    if forecasts:
        set_cached(f"nws_all_{city_key}", forecasts)
    return forecasts


async def fetch_nws_forecast(city_key: str) -> dict[str, Any] | None:
    """Soonest daytime forecast period (used by the standalone get_forecast tool)."""
    forecasts = await fetch_nws_forecasts(city_key)
    if not forecasts:
        return None
    return forecasts[min(forecasts)]


async def fetch_kalshi_markets(city_key: str) -> list[dict[str, Any]]:
    cached = get_cached(f"kalshi_{city_key}")
    if cached:
        return cached
    cfg = CITIES[city_key]
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{KALSHI_BASE}/markets",
                params={"series_ticker": cfg.kalshi_series, "status": "open", "limit": 200},
            )
            if resp.status_code == 200:
                markets = resp.json().get("markets", [])
                set_cached(f"kalshi_{city_key}", markets)
                return markets
        except Exception:
            return []
    return []


async def fetch_station_observation(city_key: str) -> dict[str, Any]:
    cached = get_cached(f"station_{city_key}")
    if cached:
        return cached
    cfg = CITIES[city_key]
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(AVIATION_WEATHER_BASE, params={"ids": cfg.metar_station, "format": "json"})
        resp.raise_for_status()
        payload = resp.json()
        if not payload:
            raise RuntimeError(f"No METAR observation for {cfg.metar_station}")
        obs = payload[0]
        result = {
            "city": city_key,
            "station": cfg.station,
            "icao": cfg.metar_station,
            "observed_at": obs.get("obsTime") or obs.get("observationTime") or "",
            "temp_c": obs.get("temp") if obs.get("temp") is not None else obs.get("tempC"),
            "wind_speed_kt": obs.get("wspd") or obs.get("windSpeed"),
            "raw": obs.get("rawOb") or obs.get("rawText") or "",
        }
        result["temp_f"] = round((float(result["temp_c"]) * 9 / 5) + 32, 1) if result["temp_c"] is not None else None
        set_cached(f"station_{city_key}", result)
        return result


async def compute_event_signals(city_key: str) -> dict[str, Any]:
    """Per-event signals for one city: one block per strictly-future settlement
    event, each scored against the forecast for its own day.
    """
    cached = get_cached(f"events_{city_key}")
    if cached:
        return cached

    cfg = CITIES[city_key]
    base = {
        "city": city_key,
        "city_label": cfg.label,
        "station": cfg.station,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    forecasts = await fetch_nws_forecasts(city_key)
    if not forecasts:
        return {**base, "error": "NWS unavailable", "events": []}

    markets = await fetch_kalshi_markets(city_key)
    today = datetime.now(ZoneInfo(_CITY_TZ.get(city_key, "America/New_York"))).date()
    result = {**base, "events": build_event_signals(markets, forecasts, cfg, today)}
    set_cached(f"events_{city_key}", result)
    return result


async def compute_signals(city_key: str) -> dict[str, Any]:
    """Flat result for the soonest future event — backward-compatible shape for the
    web API (`{"signals": [...]}`). For full per-event output use compute_event_signals.
    """
    data = await compute_event_signals(city_key)
    cfg = CITIES[city_key]
    base = {
        "city": city_key,
        "city_label": cfg.label,
        "station": cfg.station,
        "generated_at": data.get("generated_at"),
    }
    if data.get("error"):
        return {**base, "error": data["error"], "forecast": None, "signals": []}
    events = data.get("events", [])
    if not events:
        return {**base, "forecast": None, "signals": [], "note": "No future events with available forecast."}
    event = events[0]
    return {
        **base,
        "event_ticker": event["event_ticker"],
        "date": event["date"],
        "forecast": event["forecast"],
        "signals": event["signals"],
    }


def format_weather_signals(data: dict[str, Any]) -> str:
    if data.get("error"):
        return f"Error: {data['error']}"
    lines = [f"# Weather Edge — {data['city_label']}", f"Station: {data['station']}", ""]
    forecast = data["forecast"]
    lines.append(f"Forecast: {forecast['high_f']}°F — {forecast['forecast']}")
    lines.append("")
    for signal in data.get("signals", [])[:10]:
        if not signal.get("verdict"):
            continue
        lines.append(
            f"- [{signal['verdict']}] {signal['bucket']} | NWS {signal['nws_prob']}% vs market {signal['market_price']}% | edge {signal['edge']:+.1f} pts | EV {signal['net_ev_cents']:+.1f}c"
        )
    if len(lines) <= 4:
        lines.append("No positive-EV signals found.")
    return "\n".join(lines)


def format_event_signals(data: dict[str, Any]) -> str:
    """Per-event signal blocks for one city. Only liquid markets get a verdict."""
    lines = [f"# Weather Edge — {data['city_label']}", f"Station: {data['station']}", ""]
    if data.get("error"):
        return f"Error: {data['error']}"
    events = data.get("events", [])
    if not events:
        lines.append("No future events with an available forecast.")
        return "\n".join(lines)
    for event in events:
        forecast = event["forecast"]
        lines.append(f"## {event['date']} — forecast {forecast['high_f']}°F ({forecast['forecast']})")
        tradeable = [signal for signal in event["signals"] if signal.get("verdict")]
        if not tradeable:
            lines.append("- No positive-EV signals on liquid markets.")
        for signal in tradeable[:10]:
            lines.append(
                f"- [{signal['verdict']}] {signal['bucket']} | NWS {signal['nws_prob']}% vs market "
                f"{signal['market_price']}% | edge {signal['edge']:+.1f} pts | EV {signal['net_ev_cents']:+.1f}c "
                f"| vol {signal['volume']:,}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def format_all_signals(items: list[tuple[str, dict[str, Any]]]) -> str:
    summaries: list[tuple[float, str, str, dict[str, Any]]] = []
    for city_label, data in items:
        for event in data.get("events", []):
            for signal in event["signals"]:
                if signal.get("verdict"):
                    summaries.append((signal["net_ev_cents"], city_label, event["date"], signal))
    summaries.sort(key=lambda row: row[0], reverse=True)
    lines = ["# Weather Edge — Full Scan (liquid markets, future events only)", ""]
    for _, city_label, event_date, signal in summaries[:15]:
        lines.append(
            f"- {city_label} {event_date}: [{signal['verdict']}] {signal['bucket']} | market "
            f"{signal['market_price']}% | edge {signal['edge']:+.1f} pts | EV {signal['net_ev_cents']:+.1f}c "
            f"| vol {signal['volume']:,}"
        )
    if len(lines) == 2:
        lines.append("No positive-EV signals on liquid future-event markets across supported cities.")
    return "\n".join(lines)


def format_forecast(city_key: str, forecast: dict[str, Any]) -> str:
    cfg = CITIES[city_key]
    adjusted = forecast["high_f"] + cfg.forecast_bias
    return (
        f"# Forecast — {cfg.label}\n\n"
        f"Raw NWS high: {forecast['high_f']}°F\n"
        f"Bias-adjusted high: {adjusted:.1f}°F\n"
        f"Sigma: {cfg.sigma}°F\n"
        f"Forecast: {forecast['forecast']}\n"
        f"Date: {forecast['date']}"
    )


def format_station_observation(city_key: str, obs: dict[str, Any]) -> str:
    return (
        f"# Station Observation — {CITIES[city_key].label}\n\n"
        f"Station: {obs['station']} ({obs['icao']})\n"
        f"Observed at: {obs['observed_at']}\n"
        f"Temperature: {obs['temp_f']}°F\n"
        f"Wind: {obs['wind_speed_kt']} kt\n"
        f"Raw METAR: {obs['raw']}"
    )


def format_city_list() -> str:
    lines = ["# Supported Cities", ""]
    for cfg in CITIES.values():
        lines.append(
            f"- {cfg.key}: {cfg.label} | station={cfg.station} | metar={cfg.metar_station} | sigma={cfg.sigma} | bias={cfg.forecast_bias:+.1f}"
        )
    return "\n".join(lines)
