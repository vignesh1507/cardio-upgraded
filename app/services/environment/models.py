"""
Typed environmental context for a cardiology service.

This is NOT the pulmonology model with different words. Three things invert:

1. PARTICLE SIZE. Pulmonology cares about coarse PM10 — dust irritating the
   upper airway. Cardiology cares about FINE PM2.5, because those particles
   cross the alveolar barrier into the circulation and drive systemic
   inflammation, endothelial dysfunction and thrombosis. A Jaisalmer dust storm
   (PM10 1732 against PM2.5 292) is a respiratory event and a comparatively
   mild cardiac one. Same reading, opposite reasoning — so this model bands on
   ABSOLUTE PM2.5 rather than the US EPA composite index.

2. COLD BECOMES RELATIVE. Dermatology is absolute: a dew point of 4 C strips the
   skin barrier anywhere on earth. Cardiac cold risk is largely about
   acclimatisation and the SIZE OF THE DROP — housing, clothing and physiology
   adapt, so an 8 C fall in Chennai plausibly carries more excess risk than a
   colder but unremarkable day in Leh. Hence the seasonal-norm comparison, which
   the dermatology model deliberately rejected.

3. LAG SHORTENS. Skin lesions lag exposure by 1-3 days. Cardiac events cluster
   0-2 days after a pollution or cold spike, often same-day.

NOTE ON HISTORICAL AIR QUALITY
WeatherAPI's history endpoint returns NO air-quality data — not in the daily
aggregate, not hourly, not with aqi=yes. A multi-day PM2.5 mean is therefore
impossible from this provider. Air quality is CURRENT-only; temperature,
pressure and humidity have the full window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# PM2.5 — the cardiotoxic fraction. US EPA 24-hour breakpoints, which are the
# thresholds public-health guidance is written against. India's NAAQS allows 60
# and the WHO guideline is 15, so the 35 flag below sits deliberately between
# what is legal here and what is safe.
# ---------------------------------------------------------------------------
_PM25_BANDS: list[tuple[float, str, str]] = [
    (250.5, "Hazardous",
     "Severe cardiovascular risk; avoid all outdoor exertion."),
    (150.5, "Very unhealthy",
     "Strongly raises risk of cardiac events; stay indoors where possible."),
    (55.5, "Unhealthy",
     "Raises risk of myocardial infarction, arrhythmia and heart-failure "
     "decompensation; limit outdoor exertion."),
    (35.5, "Unhealthy for sensitive groups",
     "People with heart disease may notice symptoms today."),
    (12.1, "Moderate", ""),
    (0.0, "Good", ""),
]

# At or above this, PM2.5 is worth putting in front of the model at all.
PM25_RELEVANT: float = 35.0

# Ambient carbon monoxide (ug/m3). Matters here in a way it does not elsewhere:
# it stacks on the carboxyhaemoglobin a smoker already carries, cutting oxygen
# delivery to a myocardium that may already be ischaemic. WHO 24-hour guideline
# is 4 mg/m3 = 4000 ug/m3.
CO_RELEVANT_UGM3: float = 4000.0

# ---------------------------------------------------------------------------
# Thermal
# ---------------------------------------------------------------------------
# Cold drives vasoconstriction -> afterload, blood pressure and myocardial
# oxygen demand. Primary signal is the DEPARTURE from what is normal for this
# place at this time of year.
COLD_ANOMALY_C: float = 5.0
# Absolute backstop, for when no seasonal norm is available (first call, or the
# history lookup failed). Deliberately conservative.
COLD_ABSOLUTE_C: float = 10.0

# Heat: dehydration, haemoconcentration, tachycardia. Wet-bulb is used rather
# than dry-bulb because humidity blocks evaporative cooling — 35 C at 70%
# humidity is a far greater cardiac load than 40 C in dry desert air.
WETBULB_DANGER_C: float = 28.0
HEAT_INDEX_DANGER_C: float = 40.0
# India Meteorological Department heatwave rule for the plains.
HEATWAVE_ABSOLUTE_C: float = 40.0
HEAT_ANOMALY_C: float = 4.5

# ---------------------------------------------------------------------------
# Barometric. Rapid falls are associated with atrial fibrillation episodes,
# blood-pressure variability and myocardial infarction onset. Free to compute:
# the range history call we already make returns 24 hourly pressure readings
# per day.
# ---------------------------------------------------------------------------
PRESSURE_DROP_MB: float = 5.0

# Cardiac events lag a spike by 0-2 days, far shorter than dermatology's lesion
# lag. Seven days still gives a stable baseline for the anomaly comparison.
LOOKBACK_DAYS: int = 7

_FRAMING_LINE: str = (
    "Background, not a conclusion. Ambient conditions apply to everyone here — "
    "state them as fact rather than asking the patient what the weather is. "
    "Whether they were EXPOSED (outdoors, exerting, unprotected) is behaviour: "
    "ask. See EXPOSURE AND RISK-FACTOR HISTORY for weighing this against "
    "tobacco, medication and the other contributors."
)


def _band(value: float, bands: list[tuple[float, str, str]]) -> tuple[str, str]:
    for floor, label, note in bands:
        if value >= floor:
            return label, note
    return bands[-1][1], bands[-1][2]


@dataclass(frozen=True)
class SeasonalNorm:
    """
    What is normal for this place at this time of year.

    Built from the same calendar window one year ago. Crude — a single prior
    year, not a thirty-year climatology — but enough to tell an unremarkable
    Leh winter from a genuine cold snap in Chennai, which is the distinction
    that matters cardiologically.
    """

    avg_min_temp_c: float
    avg_max_temp_c: float
    days: int


@dataclass(frozen=True)
class RecentCardiacConditions:
    """Aggregate of the days preceding today, plus the barometric trend."""

    days: int
    min_temp_c: float | None = None
    max_temp_c: float | None = None
    max_heat_index_c: float | None = None
    max_wetbulb_c: float | None = None
    # Largest fall in pressure across any rolling 24 hours in the window.
    max_pressure_drop_mb: float | None = None
    norm: SeasonalNorm | None = None

    @property
    def cold_anomaly_c(self) -> float | None:
        """How far below the seasonal norm the coldest night fell."""
        if self.norm is None or self.min_temp_c is None:
            return None
        return round(self.norm.avg_min_temp_c - self.min_temp_c, 1)

    @property
    def had_cold_snap(self) -> bool:
        anomaly = self.cold_anomaly_c
        if anomaly is not None:
            return anomaly >= COLD_ANOMALY_C
        # No norm available — fall back to an absolute floor.
        return self.min_temp_c is not None and self.min_temp_c <= COLD_ABSOLUTE_C

    @property
    def heat_anomaly_c(self) -> float | None:
        if self.norm is None or self.max_temp_c is None:
            return None
        return round(self.max_temp_c - self.norm.avg_max_temp_c, 1)

    @property
    def had_heat_stress(self) -> bool:
        if self.max_wetbulb_c is not None and self.max_wetbulb_c >= WETBULB_DANGER_C:
            return True
        if self.max_heat_index_c is not None and self.max_heat_index_c >= HEAT_INDEX_DANGER_C:
            return True
        if self.max_temp_c is not None and self.max_temp_c >= HEATWAVE_ABSOLUTE_C:
            return True
        anomaly = self.heat_anomaly_c
        return anomaly is not None and anomaly >= HEAT_ANOMALY_C

    @property
    def had_pressure_drop(self) -> bool:
        return (
            self.max_pressure_drop_mb is not None
            and self.max_pressure_drop_mb >= PRESSURE_DROP_MB
        )

    @property
    def is_noteworthy(self) -> bool:
        return self.had_cold_snap or self.had_heat_stress or self.had_pressure_drop

    def summary(self) -> str:
        bits: list[str] = []
        if self.had_cold_snap:
            anomaly = self.cold_anomaly_c
            if anomaly is not None:
                bits.append(
                    f"coldest night {self.min_temp_c:.0f}C — {anomaly:.0f}C below "
                    f"normal for this time of year"
                )
            else:
                bits.append(f"coldest night {self.min_temp_c:.0f}C")
        if self.had_heat_stress:
            # Always name the DRIVER. "peak 36C" alone reads as unremarkable
            # and tells the model nothing — it was the heat index of 41C that
            # made it a cardiac heat load.
            piece = f"peak {self.max_temp_c:.0f}C" if self.max_temp_c is not None else "heat stress"
            drivers: list[str] = []
            if self.max_wetbulb_c is not None and self.max_wetbulb_c >= WETBULB_DANGER_C:
                drivers.append(f"wet-bulb {self.max_wetbulb_c:.0f}C")
            if self.max_heat_index_c is not None and self.max_heat_index_c >= HEAT_INDEX_DANGER_C:
                drivers.append(f"heat index {self.max_heat_index_c:.0f}C")
            anomaly = self.heat_anomaly_c
            if anomaly is not None and anomaly >= HEAT_ANOMALY_C:
                drivers.append(f"{anomaly:.0f}C above normal for the season")
            if drivers:
                piece += " (" + ", ".join(drivers) + ")"
            bits.append(piece)
        if self.had_pressure_drop:
            bits.append(
                f"barometric pressure fell {self.max_pressure_drop_mb:.0f} mb "
                f"within 24h"
            )
        if not bits:
            return ""
        return f"Last {self.days} days: " + "; ".join(bits)


@dataclass(frozen=True)
class EnvironmentalContext:
    """A point-in-time environmental reading for one location."""

    location_label: str
    lat: float
    lon: float
    observed_local_time: str

    temp_c: float
    feels_like_c: float
    humidity_pct: int
    condition: str
    pressure_mb: float
    heat_index_c: float | None = None
    wetbulb_c: float | None = None

    pm2_5: float | None = None
    pm10: float | None = None
    co: float | None = None
    no2: float | None = None
    o3: float | None = None
    so2: float | None = None
    aqi_us_epa: int | None = None

    recent: "RecentCardiacConditions | None" = None

    # ── Derived ────────────────────────────────────────────────────────────

    @property
    def pm25_label(self) -> str:
        if self.pm2_5 is None:
            return "unknown"
        return _band(self.pm2_5, _PM25_BANDS)[0]

    @property
    def pm25_clinical_note(self) -> str:
        if self.pm2_5 is None:
            return ""
        return _band(self.pm2_5, _PM25_BANDS)[1]

    @property
    def pm25_relevant(self) -> bool:
        return self.pm2_5 is not None and self.pm2_5 >= PM25_RELEVANT

    @property
    def co_relevant(self) -> bool:
        return self.co is not None and self.co >= CO_RELEVANT_UGM3

    @property
    def heat_now(self) -> bool:
        if self.wetbulb_c is not None and self.wetbulb_c >= WETBULB_DANGER_C:
            return True
        return self.heat_index_c is not None and self.heat_index_c >= HEAT_INDEX_DANGER_C

    @property
    def is_clinically_relevant(self) -> bool:
        if self.pm25_relevant or self.co_relevant:
            return True
        if self.heat_now:
            return True
        if self.temp_c <= COLD_ABSOLUTE_C:
            return True
        if self.recent is not None and self.recent.is_noteworthy:
            return True
        return False

    def to_prompt_block(self) -> str:
        lines = [
            f"Location: {self.location_label} (local time {self.observed_local_time})",
            f"Weather: {self.temp_c:.0f}C (feels {self.feels_like_c:.0f}C), "
            f"humidity {self.humidity_pct}%, {self.condition.lower()}",
        ]
        if self.wetbulb_c is not None and self.wetbulb_c >= WETBULB_DANGER_C:
            lines.append(
                f"Wet-bulb {self.wetbulb_c:.0f}C — humidity is blocking "
                f"evaporative cooling, so the cardiovascular load is higher than "
                f"the air temperature suggests."
            )
        if self.pm2_5 is not None:
            aq = f"PM2.5 {self.pm2_5:.0f} ug/m3 — {self.pm25_label}"
            if self.pm10 is not None:
                aq += f" (PM10 {self.pm10:.0f})"
            lines.append(aq)
            note = self.pm25_clinical_note
            if note:
                lines.append(note)
        if self.co_relevant:
            lines.append(
                f"Ambient carbon monoxide {self.co:.0f} ug/m3 — relevant on top "
                f"of any tobacco use, which already raises carboxyhaemoglobin."
            )
        if self.recent is not None:
            recent_line = self.recent.summary()
            if recent_line:
                lines.append(recent_line)
        lines.append(_FRAMING_LINE)
        return "[LOCAL CONDITIONS]\n" + "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "location": self.location_label,
            "lat": self.lat,
            "lon": self.lon,
            "observed_local_time": self.observed_local_time,
            "temp_c": self.temp_c,
            "feels_like_c": self.feels_like_c,
            "humidity_pct": self.humidity_pct,
            "condition": self.condition,
            "pressure_mb": self.pressure_mb,
            "heat_index_c": self.heat_index_c,
            "wetbulb_c": self.wetbulb_c,
            "pm2_5": self.pm2_5,
            "pm25_label": self.pm25_label,
            "pm10": self.pm10,
            "co": self.co,
            "no2": self.no2,
            "o3": self.o3,
            "so2": self.so2,
            "aqi_us_epa": self.aqi_us_epa,
            "clinically_relevant": self.is_clinically_relevant,
            "recent": (
                {
                    "days": self.recent.days,
                    "min_temp_c": self.recent.min_temp_c,
                    "max_temp_c": self.recent.max_temp_c,
                    "cold_anomaly_c": self.recent.cold_anomaly_c,
                    "heat_anomaly_c": self.recent.heat_anomaly_c,
                    "max_wetbulb_c": self.recent.max_wetbulb_c,
                    "max_pressure_drop_mb": self.recent.max_pressure_drop_mb,
                    "had_cold_snap": self.recent.had_cold_snap,
                    "had_heat_stress": self.recent.had_heat_stress,
                    "had_pressure_drop": self.recent.had_pressure_drop,
                }
                if self.recent else None
            ),
        }
