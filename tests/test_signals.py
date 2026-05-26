"""Tests for event-aware signal logic (defects #2 and liquidity gate)."""
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from weather_edge_mcp.core import (  # noqa: E402
    CITIES,
    build_event_signals,
    parse_event_date,
    score_market,
)

CFG = CITIES["nyc"]


def make_market(event_ticker, sub, *, bid, ask, volume, ticker="T", strike_type=""):
    return {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "yes_sub_title": sub,
        "subtitle": sub,
        "strike_type": strike_type,
        "yes_bid_dollars": bid,
        "yes_ask_dollars": ask,
        "volume_fp": volume,
    }


class ParseEventDateTests(unittest.TestCase):
    def test_parses_event_ticker_to_iso_date(self):
        self.assertEqual(parse_event_date("KXHIGHNY-26MAY26"), "2026-05-26")

    def test_parses_date_segment_from_full_market_ticker(self):
        self.assertEqual(parse_event_date("KXHIGHNY-26MAY26-T84"), "2026-05-26")

    def test_returns_none_for_unparseable(self):
        self.assertIsNone(parse_event_date("KXHIGHNY"))


class ScoreMarketLiquidityTests(unittest.TestCase):
    def test_penny_one_sided_quote_is_not_tradeable_and_has_no_verdict(self):
        # bid=0 means no real bid; classic fabricated-edge source.
        m = make_market("KXHIGHNY-26MAY26", "76° or below", bid=0.0, ask=0.01, volume=50000)
        sig = score_market(m, forecast_high=75.0, cfg=CFG)
        self.assertFalse(sig["tradeable"])
        self.assertEqual(sig["verdict"], "")

    def test_liquid_positive_ev_market_gets_verdict(self):
        # Two-sided, tight spread, real volume, model thinks it's underpriced.
        m = make_market("KXHIGHNY-26MAY26", "76° or below", bid=0.55, ask=0.60, volume=5000)
        sig = score_market(m, forecast_high=75.0, cfg=CFG)
        self.assertTrue(sig["tradeable"])
        self.assertNotEqual(sig["verdict"], "")


class BuildEventSignalsTests(unittest.TestCase):
    def test_excludes_today_and_past_events_keeps_future_scored_against_own_date(self):
        today = date(2026, 5, 25)
        forecasts = {
            "2026-05-26": {"high_f": 75, "date": "2026-05-26", "forecast": "Sunny"},
            "2026-05-27": {"high_f": 88, "date": "2026-05-27", "forecast": "Hot"},
        }
        markets = [
            # today's event — must be excluded entirely (settling, realized temp)
            make_market("KXHIGHNY-26MAY25", "81° or below", bid=0.55, ask=0.60, volume=5000),
            # tomorrow's event — kept, scored vs 75F forecast
            make_market("KXHIGHNY-26MAY26", "76° or below", bid=0.55, ask=0.60, volume=5000),
            # day-after — kept, scored vs 88F forecast
            make_market("KXHIGHNY-26MAY27", "85° or above", bid=0.40, ask=0.45, volume=5000),
        ]
        blocks = build_event_signals(markets, forecasts, CFG, today)

        dates = [b["date"] for b in blocks]
        self.assertEqual(dates, ["2026-05-26", "2026-05-27"])  # today excluded, sorted asc
        self.assertEqual(blocks[0]["forecast"]["high_f"], 75)
        self.assertEqual(blocks[1]["forecast"]["high_f"], 88)

    def test_excludes_future_event_with_no_forecast(self):
        today = date(2026, 5, 25)
        forecasts = {"2026-05-26": {"high_f": 75, "date": "2026-05-26", "forecast": "Sunny"}}
        markets = [
            make_market("KXHIGHNY-26MAY26", "76° or below", bid=0.55, ask=0.60, volume=5000),
            # 8 days out — beyond NWS horizon, no forecast → excluded
            make_market("KXHIGHNY-26JUN02", "80° or above", bid=0.40, ask=0.45, volume=5000),
        ]
        blocks = build_event_signals(markets, forecasts, CFG, today)
        self.assertEqual([b["date"] for b in blocks], ["2026-05-26"])


if __name__ == "__main__":
    unittest.main()
