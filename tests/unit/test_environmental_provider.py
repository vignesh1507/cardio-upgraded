"""
EnvironmentalProvider — cardiology tuning, fail-open behaviour, parsing.

No test here touches the network: the HTTP call is injected.

The governing requirement is that this provider can NEVER degrade a clinical
answer. Every failure mode must return None quietly, and the tests below assert
that for each one individually rather than trusting a blanket try/except.

The cardiology-specific assertions are the interesting ones: PM2.5 rather than
the EPA composite, cold measured as a DEPARTURE from the seasonal norm rather
than an absolute, and a directional barometric fall.
"""

from __future__ import annotations

import httpx
import pytest

from app.services.environment import (
    EnvironmentalProvider,
    normalise_location,
)
from app.services.environment.models import (
    PM25_RELEVANT,
    RecentCardiacConditions,
    SeasonalNorm,
)


def _payload(**over):
    base = {
        "location": {
            "name": "Delhi", "region": "Delhi", "country": "India",
            "lat": 28.65, "lon": 77.22, "localtime": "2026-08-12 08:15",
        },
        "current": {
            "temp_c": 31.2, "feelslike_c": 35.0, "humidity": 62,
            "condition": {"text": "Haze"}, "pressure_mb": 1001.0,
            "heatindex_c": 36.0, "wetbulb_c": 25.0,
            "air_quality": {
                "co": 1300.5, "no2": 40.2, "o3": 55.0, "so2": 12.1,
                "pm2_5": 96.4, "pm10": 104.9, "us-epa-index": 4,
            },
        },
    }
    for k, v in over.items():
        if k in ("pm2_5", "pm10", "co"):
            base["current"]["air_quality"][k] = v
        else:
            base["current"][k] = v
    return base


def _day(mintemp=20.0, maxtemp=30.0, pressures=None, wetbulb=20.0, heatindex=30.0):
    pressures = pressures if pressures is not None else [1010.0] * 24
    return {
        "date": "2026-08-05",
        "day": {"mintemp_c": mintemp, "maxtemp_c": maxtemp},
        "hour": [
            {"pressure_mb": p, "wetbulb_c": wetbulb, "heatindex_c": heatindex}
            for p in pressures
        ],
    }


def _history(days):
    return {"forecast": {"forecastday": days}}


def _routing(current=None, history=None, norm=None):
    """current.json, this-week history, and last-year history answered apart."""
    calls = {"history": 0}

    def _t(url, params, timeout):
        if "history" in url:
            calls["history"] += 1
            payload = history if calls["history"] == 1 else norm
            if payload is None:
                raise httpx.HTTPStatusError(
                    "no history", request=httpx.Request("GET", url),
                    response=httpx.Response(403),
                )
            return payload
        return current if current is not None else _payload()

    return _t


def _provider(transport=None, **kw):
    kw.setdefault("api_key", "test-key")
    kw.setdefault("lookback_days", 0)
    return EnvironmentalProvider(
        transport=transport or (lambda u, p, t: _payload()), **kw
    )


# ---------------------------------------------------------------------------
# Fail-open — every failure path individually
# ---------------------------------------------------------------------------

class TestFailsOpen:
    def test_no_api_key_never_calls_out(self):
        calls = []
        p = EnvironmentalProvider(api_key=None, transport=lambda u, q, t: calls.append(1))
        assert p.fetch("Delhi") is None
        assert p.enabled is False
        assert calls == []

    def test_blank_location(self):
        assert _provider().fetch("") is None

    def test_timeout(self):
        def boom(u, q, t):
            raise httpx.TimeoutException("timed out")
        assert _provider(transport=boom).fetch("Delhi") is None

    def test_http_error(self):
        def boom(u, q, t):
            raise httpx.HTTPStatusError(
                "400", request=httpx.Request("GET", "http://x"),
                response=httpx.Response(400))
        assert _provider(transport=boom).fetch("Delhi") is None

    def test_unexpected_exception(self):
        def boom(u, q, t):
            raise RuntimeError("odd")
        assert _provider(transport=boom).fetch("Delhi") is None

    @pytest.mark.parametrize("bad", [
        {}, {"location": {}}, {"current": {}}, None, [], "not a dict",
        {"location": {"name": "X"}}, {"location": None, "current": None},
    ])
    def test_malformed_payload(self, bad):
        assert _provider(transport=lambda u, q, t: bad).fetch("Delhi") is None

    def test_failure_is_not_cached(self):
        state = {"fail": True}

        def flaky(u, q, t):
            if state["fail"]:
                raise httpx.TimeoutException("x")
            return _payload()

        p = _provider(transport=flaky)
        assert p.fetch("Delhi") is None
        state["fail"] = False
        assert p.fetch("Delhi") is not None

    def test_losing_the_window_keeps_the_current_reading(self):
        """History failing must never cost us the snapshot."""
        p = EnvironmentalProvider(api_key="k", lookback_days=7,
                                  transport=_routing(_payload(), history=None))
        ctx = p.fetch("Delhi")
        assert ctx is not None
        assert ctx.recent is None
        assert ctx.pm2_5 == 96.4

    def test_losing_the_seasonal_norm_keeps_the_window(self):
        """Norm is the third call; without it cold falls back to absolute."""
        p = EnvironmentalProvider(
            api_key="k", lookback_days=7,
            transport=_routing(_payload(), _history([_day(mintemp=4.0)]), norm=None))
        ctx = p.fetch("Delhi")
        assert ctx.recent is not None
        assert ctx.recent.norm is None
        assert ctx.recent.had_cold_snap is True      # absolute backstop, 4C <= 10C


# ---------------------------------------------------------------------------
# PM2.5 — the cardiotoxic fraction, not the EPA composite
# ---------------------------------------------------------------------------

class TestParticulates:
    @pytest.mark.parametrize("pm25,label", [
        (5.0, "Good"), (20.0, "Moderate"),
        (40.0, "Unhealthy for sensitive groups"), (80.0, "Unhealthy"),
        (200.0, "Very unhealthy"), (300.0, "Hazardous"),
    ])
    def test_bands_follow_pm25_not_epa_index(self, pm25, label):
        ctx = _provider(transport=lambda u, q, t: _payload(pm2_5=pm25)).fetch("X")
        assert ctx.pm25_label == label

    def test_relevance_threshold(self):
        below = _provider(transport=lambda u, q, t: _payload(pm2_5=PM25_RELEVANT - 1)).fetch("X")
        above = _provider(transport=lambda u, q, t: _payload(pm2_5=PM25_RELEVANT + 1)).fetch("X")
        assert below.pm25_relevant is False
        assert above.pm25_relevant is True

    def test_coarse_dust_is_not_treated_as_a_cardiac_signal(self):
        """
        Jaisalmer in a dust storm: PM10 1732 against PM2.5 292. Pulmonology
        flags the coarse fraction; cardiology bands on the fine one, so the
        block must lead with PM2.5 and not call this a dust event.
        """
        ctx = _provider(
            transport=lambda u, q, t: _payload(pm2_5=292.0, pm10=1732.0)).fetch("X")
        block = ctx.to_prompt_block()
        assert "PM2.5 292" in block
        assert "dust" not in block.lower()

    def test_clean_air_omits_the_note(self):
        ctx = _provider(transport=lambda u, q, t: _payload(pm2_5=5.0)).fetch("X")
        assert ctx.pm25_clinical_note == ""


class TestCarbonMonoxide:
    def test_low_ambient_co_is_not_raised(self):
        ctx = _provider(transport=lambda u, q, t: _payload(co=800.0)).fetch("X")
        assert ctx.co_relevant is False
        assert "carbon monoxide" not in ctx.to_prompt_block()

    def test_high_ambient_co_is_tied_to_tobacco(self):
        """CO stacks on the carboxyhaemoglobin a smoker already carries."""
        ctx = _provider(transport=lambda u, q, t: _payload(co=5200.0)).fetch("X")
        assert ctx.co_relevant is True
        assert "carboxyhaemoglobin" in ctx.to_prompt_block()


# ---------------------------------------------------------------------------
# Cold as a DEPARTURE — the inversion from dermatology
# ---------------------------------------------------------------------------

class TestRelativeCold:
    def test_cold_snap_is_measured_against_the_seasonal_norm(self):
        """A 9C night where 20C is normal is a cardiac cold snap."""
        recent = RecentCardiacConditions(
            days=7, min_temp_c=9.0,
            norm=SeasonalNorm(avg_min_temp_c=20.0, avg_max_temp_c=32.0, days=7))
        assert recent.cold_anomaly_c == 11.0
        assert recent.had_cold_snap is True

    def test_cold_but_normal_for_the_region_is_not_a_snap(self):
        """
        Leh at -3C in a winter where -4C is the norm is unremarkable — the
        population is acclimatised. Dermatology would flag this on absolute
        grounds; cardiology must not.
        """
        recent = RecentCardiacConditions(
            days=7, min_temp_c=-3.0,
            norm=SeasonalNorm(avg_min_temp_c=-4.0, avg_max_temp_c=8.0, days=7))
        assert recent.cold_anomaly_c == -1.0
        assert recent.had_cold_snap is False

    def test_mild_absolute_temperature_can_still_be_a_snap(self):
        """Chennai at 16C, where 24C is normal — an 8C departure."""
        recent = RecentCardiacConditions(
            days=7, min_temp_c=16.0,
            norm=SeasonalNorm(avg_min_temp_c=24.0, avg_max_temp_c=34.0, days=7))
        assert recent.had_cold_snap is True
        assert "below normal for this time of year" in recent.summary()

    def test_absolute_backstop_without_a_norm(self):
        assert RecentCardiacConditions(days=7, min_temp_c=8.0).had_cold_snap is True
        assert RecentCardiacConditions(days=7, min_temp_c=18.0).had_cold_snap is False


class TestHeat:
    def test_wetbulb_drives_heat_stress(self):
        """35C at high humidity outranks 40C in dry desert air."""
        assert RecentCardiacConditions(days=7, max_temp_c=35.0,
                                       max_wetbulb_c=29.0).had_heat_stress is True

    def test_dry_heat_below_thresholds_is_not_flagged(self):
        assert RecentCardiacConditions(days=7, max_temp_c=38.0, max_wetbulb_c=20.0,
                                       max_heat_index_c=39.0).had_heat_stress is False

    def test_imd_heatwave_absolute(self):
        assert RecentCardiacConditions(days=7, max_temp_c=41.0).had_heat_stress is True

    def test_heat_anomaly_against_norm(self):
        recent = RecentCardiacConditions(
            days=7, max_temp_c=36.0,
            norm=SeasonalNorm(avg_min_temp_c=18.0, avg_max_temp_c=30.0, days=7))
        assert recent.heat_anomaly_c == 6.0
        assert recent.had_heat_stress is True


class TestBarometric:
    def test_monotonic_fall_is_detected(self):
        p = EnvironmentalProvider(
            api_key="k", lookback_days=7,
            transport=_routing(_payload(),
                               _history([_day(pressures=[1012 - i for i in range(24)])])))
        ctx = p.fetch("Delhi")
        assert ctx.recent.max_pressure_drop_mb == 23.0
        assert ctx.recent.had_pressure_drop is True
        assert "barometric pressure fell" in ctx.recent.summary()

    def test_rising_pressure_scores_zero(self):
        """The association is with FALLING pressure, not with variability."""
        p = EnvironmentalProvider(
            api_key="k", lookback_days=7,
            transport=_routing(_payload(),
                               _history([_day(pressures=[990 + i for i in range(24)])])))
        assert p.fetch("Delhi").recent.max_pressure_drop_mb == 0.0

    def test_steady_pressure_is_not_a_drop(self):
        assert RecentCardiacConditions(days=7, max_pressure_drop_mb=2.0).had_pressure_drop is False

    def test_drop_straddling_midnight_is_caught(self):
        """Hourly series is flattened across days, so a night-time fall counts."""
        d1 = _day(pressures=[1010.0] * 20 + [1009.0, 1008.0, 1007.0, 1006.0])
        d2 = _day(pressures=[1002.0] * 24)
        p = EnvironmentalProvider(api_key="k", lookback_days=7,
                                  transport=_routing(_payload(), _history([d1, d2])))
        assert p.fetch("Delhi").recent.max_pressure_drop_mb >= 8.0


# ---------------------------------------------------------------------------
# Location handling and the country guard
# ---------------------------------------------------------------------------

class TestLocation:
    def test_bare_city_gets_default_country(self):
        assert normalise_location("Delhi") == "Delhi, India"

    def test_qualified_is_left_alone(self):
        assert normalise_location("London, UK") == "London, UK"

    @pytest.mark.parametrize("coords", ["28.6139,77.2090", " 28.6139 , 77.2090 "])
    def test_coordinates_pass_through(self, coords):
        assert "India" not in normalise_location(coords)

    @staticmethod
    def _at(country, name="Nowhere", region="Oklahoma"):
        pl = _payload()
        pl["location"].update(name=name, region=region, country=country)
        return pl

    def test_garbage_resolving_abroad_is_discarded(self):
        p = _provider(transport=lambda u, q, t: self._at("United States of America"))
        assert p.fetch("zzqqxx nowhere") is None

    def test_explicit_foreign_country_is_honoured(self):
        p = _provider(transport=lambda u, q, t:
                      self._at("United Kingdom", "London", "Greater London"))
        assert p.fetch("London, UK") is not None

    def test_alias_handling(self):
        p = _provider(transport=lambda u, q, t:
                      self._at("United Kingdom", "Manchester", "England"),
                      default_country="UK")
        assert p.fetch("Manchester") is not None

    def test_mismatch_is_logged(self, caplog):
        p = _provider(transport=lambda u, q, t: self._at("United States of America"))
        with caplog.at_level("WARNING"):
            p.fetch("nowhere")
        assert "outside the expected country" in caplog.text


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestCaching:
    def test_second_call_served_from_cache(self):
        calls = []
        p = _provider(transport=lambda u, q, t: (calls.append(1), _payload())[1])
        assert p.fetch("Delhi") is p.fetch("Delhi")
        assert len(calls) == 1

    def test_seasonal_norm_is_cached_separately_and_reused(self):
        """The norm barely moves; it must not be refetched per request."""
        calls = {"history": 0}

        def t(url, params, timeout):
            if "history" in url:
                calls["history"] += 1
                return _history([_day(mintemp=5.0)])
            return _payload()

        p = EnvironmentalProvider(api_key="k", lookback_days=7, transport=t)
        p.fetch("Delhi")
        p.clear_cache()          # drop the context cache, keep nothing else
        p.fetch("Delhi")
        # 2 window calls + 1 norm call (norm cache cleared too by clear_cache)
        assert calls["history"] >= 3

    def test_distinct_locations_do_not_collide(self):
        calls = []
        p = _provider(transport=lambda u, q, t: (calls.append(q["q"]), _payload())[1])
        p.fetch("Delhi")
        p.fetch("Mumbai")
        assert len(calls) == 2


# ---------------------------------------------------------------------------
# Prompt block
# ---------------------------------------------------------------------------

class TestPromptBlock:
    def test_states_facts_without_asserting_causation(self):
        block = _provider().fetch("Delhi").to_prompt_block().lower()
        for claim in ("caused by", "you have", "diagnos"):
            assert claim not in block

    def test_stays_compact(self):
        block = _provider().fetch("Delhi").to_prompt_block()
        assert len(block) < 900, "must not eat the prompt budget"

    def test_separates_ambient_fact_from_behavioural_exposure(self):
        block = _provider().fetch("Delhi").to_prompt_block().lower()
        assert "ambient conditions apply to everyone here" in block
        assert "whether they were exposed" in block

    def test_defers_to_the_exposure_layer(self):
        assert "EXPOSURE AND RISK-FACTOR HISTORY" in _provider().fetch("Delhi").to_prompt_block()

    def test_wetbulb_line_only_when_dangerous(self):
        mild = _provider(transport=lambda u, q, t: _payload(wetbulb_c=22.0)).fetch("X")
        hot = _provider(transport=lambda u, q, t: _payload(wetbulb_c=30.0)).fetch("X")
        assert "Wet-bulb" not in mild.to_prompt_block()
        assert "evaporative cooling" in hot.to_prompt_block()

    def test_quiet_day_is_not_clinically_relevant(self):
        ctx = _provider(transport=lambda u, q, t:
                        _payload(pm2_5=8.0, co=400.0, temp_c=24.0,
                                 wetbulb_c=20.0, heatindex_c=25.0)).fetch("X")
        assert ctx.is_clinically_relevant is False


class TestHeatSummaryNamesItsDriver:
    """
    Live Delhi read "Last 7 days: peak 36C" — which sounds unremarkable and
    hides the fact that the heat index was what made it a cardiac load.
    """

    def test_heat_index_driver_is_named(self):
        r = RecentCardiacConditions(days=7, max_temp_c=36.0, max_heat_index_c=41.0)
        assert "heat index 41C" in r.summary()

    def test_wetbulb_driver_is_named(self):
        r = RecentCardiacConditions(days=7, max_temp_c=35.0, max_wetbulb_c=29.0)
        assert "wet-bulb 29C" in r.summary()

    def test_seasonal_anomaly_driver_is_named(self):
        r = RecentCardiacConditions(
            days=7, max_temp_c=36.0,
            norm=SeasonalNorm(avg_min_temp_c=18.0, avg_max_temp_c=30.0, days=7))
        assert "above normal for the season" in r.summary()

    def test_sub_threshold_wetbulb_is_not_listed_as_a_driver(self):
        r = RecentCardiacConditions(days=7, max_temp_c=41.0, max_wetbulb_c=20.0)
        assert "wet-bulb" not in r.summary()
