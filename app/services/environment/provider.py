"""
Environmental context provider — WeatherAPI.com, tuned for cardiology.

Design constraints, in priority order:

1. FAIL OPEN. Supplementary colour, never a precondition for a clinical answer.
   Every failure path returns None and the pipeline carries on.
2. NEVER BLOCK. Short timeout; the request already makes several sequential
   upstream hops before the LLM.
3. CACHE. Air quality updates hourly at best. The seasonal norm barely moves at
   all, so it gets its own much longer-lived cache.

Three calls, each failing independently so losing one never costs the others:

    current.json                     temperature, wet-bulb, pressure, PM2.5, CO
    history.json (range, this week)  daily min/max + 24 hourly pressures per day
    history.json (range, last year)  the seasonal norm to measure anomaly against

The third is what makes cardiac cold risk meaningful. Cold events are about
acclimatisation and the size of the departure, not the absolute reading — so we
need to know what "normal" looks like here at this time of year.

Location handling repeats the trap found in the sibling services: WeatherAPI
resolves bare names against a global gazetteer, so "Delhi" alone returns Delhi,
ONTARIO. Unqualified input gets the default country appended, and a result that
still lands abroad is discarded rather than used.
"""

from __future__ import annotations

import datetime
import re
import threading
import time
from dataclasses import replace
from typing import Any, Callable

import httpx

from app.services.environment.models import (
    LOOKBACK_DAYS,
    EnvironmentalContext,
    RecentCardiacConditions,
    SeasonalNorm,
)
from graphrag.utils.logger import get_logger

logger = get_logger(__name__)

_BASE_URL = "https://api.weatherapi.com/v1/current.json"
_HISTORY_URL = "https://api.weatherapi.com/v1/history.json"

_LATLON_RE = re.compile(r"^\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*$")


class _TTLCache:
    """Small thread-safe TTL cache. Bounded so hostile input cannot grow it."""

    def __init__(self, ttl_s: float, max_entries: int = 512):
        self._ttl = ttl_s
        self._max = max_entries
        self._data: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            expires_at, value = hit
            if time.monotonic() >= expires_at:
                self._data.pop(key, None)
                return None
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            if len(self._data) >= self._max:
                oldest = min(self._data, key=lambda k: self._data[k][0])
                self._data.pop(oldest, None)
            self._data[key] = (time.monotonic() + self._ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def normalise_location(raw: str, default_country: str = "India") -> str:
    """Make a user-supplied location unambiguous."""
    loc = (raw or "").strip()
    if not loc:
        return ""
    if _LATLON_RE.match(loc):
        return loc.replace(" ", "")
    if "," in loc:
        return loc
    return f"{loc}, {default_country}"


_COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "uk": ("united kingdom", "great britain", "britain"),
    "usa": ("united states", "united states of america"),
    "us": ("united states", "united states of america"),
    "uae": ("united arab emirates",),
    "india": ("india",),
}


def _country_matches(resolved_label: str, expected: str) -> bool:
    label = (resolved_label or "").strip().lower()
    want = (expected or "").strip().lower()
    if not want:
        return True
    return any(label.endswith(c) for c in {want, *_COUNTRY_ALIASES.get(want, ())})


def _was_country_assumed(raw: str) -> bool:
    """
    True when we appended the default country because the caller did not.

    The gazetteer is fuzzy: "zzqqxx nowhere" with ", India" appended resolves to
    Nowhere, OKLAHOMA, and "asdfghjkl" matches La India in MEXICO. Either would
    hand an Indian patient conditions from the wrong continent.
    """
    loc = (raw or "").strip()
    return bool(loc) and "," not in loc and not _LATLON_RE.match(loc)


def _f(source: dict, field: str) -> float | None:
    v = source.get(field)
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class EnvironmentalProvider:
    """Weather + air quality for a location, cached and fail-open."""

    def __init__(
        self,
        api_key: str | None,
        *,
        timeout_s: float = 2.5,
        cache_ttl_s: float = 3600.0,
        norm_cache_ttl_s: float = 7 * 24 * 3600.0,
        default_country: str = "India",
        lookback_days: int = LOOKBACK_DAYS,
        transport: Callable[[str, dict[str, str], float], dict] | None = None,
    ):
        self._api_key = api_key
        self._timeout = timeout_s
        self._default_country = default_country
        self._lookback_days = max(0, lookback_days)
        self._cache = _TTLCache(cache_ttl_s)
        # A seasonal norm does not change hour to hour; caching it for a week
        # keeps the third call off the hot path almost always.
        self._norm_cache = _TTLCache(norm_cache_ttl_s)
        self._transport = transport or self._http_get

    @staticmethod
    def _http_get(url: str, params: dict[str, str], timeout_s: float) -> dict:
        resp = httpx.get(url, params=params, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json()

    @property
    def enabled(self) -> bool:
        return bool(self._api_key)

    # ── Public ─────────────────────────────────────────────────────────────

    def fetch(self, location: str) -> EnvironmentalContext | None:
        if not self.enabled:
            return None

        key = normalise_location(location, self._default_country)
        if not key:
            return None

        cached = self._cache.get(key)
        if cached is not None:
            logger.debug("Environmental cache hit for %s", key)
            return cached

        try:
            payload = self._transport(
                _BASE_URL,
                {"key": self._api_key, "q": key, "aqi": "yes"},
                self._timeout,
            )
        except Exception as exc:                    # noqa: BLE001 - fail open
            logger.warning(
                "Environmental lookup failed for %s (%s: %s) — continuing without it",
                key, type(exc).__name__, str(exc)[:120],
            )
            return None

        ctx = self._parse(payload)
        if ctx is None:
            logger.warning("Environmental payload unusable for %s", key)
            return None

        if _was_country_assumed(location) and not _country_matches(
            ctx.location_label, self._default_country
        ):
            logger.warning(
                "Environmental lookup for %r resolved to %r — outside the "
                "expected country (%s); discarding rather than advising on the "
                "wrong place",
                location, ctx.location_label, self._default_country,
            )
            return None

        recent = self._fetch_recent(key)
        if recent is not None:
            ctx = replace(ctx, recent=recent)

        self._cache.put(key, ctx)
        return ctx

    # ── Window + seasonal norm ─────────────────────────────────────────────

    def _history_range(self, key: str, start, end) -> dict | None:
        try:
            return self._transport(
                _HISTORY_URL,
                {
                    "key": self._api_key, "q": key,
                    "dt": start.isoformat(), "end_dt": end.isoformat(),
                },
                self._timeout,
            )
        except Exception as exc:                    # noqa: BLE001 - fail open
            logger.info(
                "Environmental history unavailable for %s (%s)", key, type(exc).__name__
            )
            return None

    def _fetch_recent(self, key: str) -> RecentCardiacConditions | None:
        if self._lookback_days <= 0:
            return None
        today = datetime.date.today()
        payload = self._history_range(
            key,
            today - datetime.timedelta(days=self._lookback_days),
            today - datetime.timedelta(days=1),
        )
        if payload is None:
            return None
        recent = self._parse_recent(payload)
        if recent is None:
            return None
        norm = self._seasonal_norm(key, today)
        return replace(recent, norm=norm) if norm else recent

    def _seasonal_norm(self, key: str, today: datetime.date) -> SeasonalNorm | None:
        """
        What is normal here at this time of year, from the same window a year
        ago. Cached hard — it is stable for weeks.
        """
        cache_key = f"{key}|{today.isocalendar()[1]}"
        hit = self._norm_cache.get(cache_key)
        if hit is not None:
            return hit
        try:
            last_year = today.replace(year=today.year - 1)
        except ValueError:                          # 29 Feb
            last_year = today - datetime.timedelta(days=365)
        payload = self._history_range(
            key,
            last_year - datetime.timedelta(days=self._lookback_days),
            last_year,
        )
        if payload is None:
            return None
        norm = self._parse_norm(payload)
        if norm is not None:
            self._norm_cache.put(cache_key, norm)
        return norm

    @staticmethod
    def _days_of(payload: object) -> list[dict]:
        if not isinstance(payload, dict):
            return []
        fc = payload.get("forecast")
        days = (fc or {}).get("forecastday") if isinstance(fc, dict) else None
        return [d for d in days if isinstance(d, dict)] if isinstance(days, list) else []

    @classmethod
    def _parse_norm(cls, payload: object) -> SeasonalNorm | None:
        mins: list[float] = []
        maxs: list[float] = []
        for entry in cls._days_of(payload):
            day = entry.get("day")
            if not isinstance(day, dict):
                continue
            lo, hi = _f(day, "mintemp_c"), _f(day, "maxtemp_c")
            if lo is not None:
                mins.append(lo)
            if hi is not None:
                maxs.append(hi)
        if not mins or not maxs:
            return None
        return SeasonalNorm(
            avg_min_temp_c=round(sum(mins) / len(mins), 1),
            avg_max_temp_c=round(sum(maxs) / len(maxs), 1),
            days=len(mins),
        )

    @classmethod
    def _parse_recent(cls, payload: object) -> RecentCardiacConditions | None:
        days = cls._days_of(payload)
        if not days:
            return None

        mins: list[float] = []
        maxs: list[float] = []
        heat: list[float] = []
        wetbulb: list[float] = []
        # Hourly pressures, in order, across the whole window — the rolling
        # 24-hour fall is computed over the flattened series so a drop that
        # straddles midnight is not missed.
        pressures: list[float] = []

        for entry in days:
            day = entry.get("day")
            if isinstance(day, dict):
                lo, hi = _f(day, "mintemp_c"), _f(day, "maxtemp_c")
                if lo is not None:
                    mins.append(lo)
                if hi is not None:
                    maxs.append(hi)
            hours = entry.get("hour")
            if isinstance(hours, list):
                for h in hours:
                    if not isinstance(h, dict):
                        continue
                    p = _f(h, "pressure_mb")
                    if p is not None:
                        pressures.append(p)
                    hi_c = _f(h, "heatindex_c")
                    if hi_c is not None:
                        heat.append(hi_c)
                    wb = _f(h, "wetbulb_c")
                    if wb is not None:
                        wetbulb.append(wb)

        return RecentCardiacConditions(
            days=len(days),
            min_temp_c=min(mins) if mins else None,
            max_temp_c=max(maxs) if maxs else None,
            max_heat_index_c=max(heat) if heat else None,
            max_wetbulb_c=max(wetbulb) if wetbulb else None,
            max_pressure_drop_mb=cls._max_24h_drop(pressures),
        )

    @staticmethod
    def _max_24h_drop(pressures: list[float]) -> float | None:
        """
        Largest FALL from any hourly sample to any sample within the next 24h.

        Directional on purpose: pressure rising 6 mb scores zero, because the
        association with atrial fibrillation onset and myocardial infarction is
        with falling pressure, not with variability. A peak partway through the
        window still counts — 1000 -> 1006 -> 1000 contains a real 6 mb fall and
        is reported as one.
        """
        if len(pressures) < 2:
            return None
        window = 24
        best = 0.0
        for i, start in enumerate(pressures):
            for later in pressures[i + 1 : i + 1 + window]:
                drop = start - later
                if drop > best:
                    best = drop
        return round(best, 1) if best > 0 else 0.0

    def clear_cache(self) -> None:
        self._cache.clear()
        self._norm_cache.clear()

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    # ── Parsing ────────────────────────────────────────────────────────────

    @staticmethod
    def _parse(payload: dict) -> EnvironmentalContext | None:
        if not isinstance(payload, dict):
            return None
        loc = payload.get("location")
        cur = payload.get("current")
        if not isinstance(loc, dict) or not isinstance(cur, dict):
            return None

        aq = cur.get("air_quality")
        if not isinstance(aq, dict):
            aq = {}

        label = ", ".join(
            str(loc[k]) for k in ("name", "region", "country") if loc.get(k)
        )

        epa = aq.get("us-epa-index")
        try:
            epa = int(epa) if epa is not None else None
        except (TypeError, ValueError):
            epa = None

        try:
            return EnvironmentalContext(
                location_label      = label or "unknown location",
                lat                 = float(loc.get("lat", 0.0)),
                lon                 = float(loc.get("lon", 0.0)),
                observed_local_time = str(loc.get("localtime", "")),
                temp_c              = float(cur.get("temp_c", 0.0)),
                feels_like_c        = float(cur.get("feelslike_c", cur.get("temp_c", 0.0))),
                humidity_pct        = int(cur.get("humidity", 0)),
                condition           = str((cur.get("condition") or {}).get("text", "")),
                pressure_mb         = float(cur.get("pressure_mb", 0.0)),
                heat_index_c        = _f(cur, "heatindex_c"),
                wetbulb_c           = _f(cur, "wetbulb_c"),
                pm2_5               = _f(aq, "pm2_5"),
                pm10                = _f(aq, "pm10"),
                co                  = _f(aq, "co"),
                no2                 = _f(aq, "no2"),
                o3                  = _f(aq, "o3"),
                so2                 = _f(aq, "so2"),
                aqi_us_epa          = epa,
            )
        except (TypeError, ValueError):
            return None
