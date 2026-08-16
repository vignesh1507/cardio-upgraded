"""
Tobacco extraction must not record a DENIAL as a positive finding.

"no i don't smoke" matched \\bsmoke\\b and stored tobacco_use in clinical state,
which would carry a non-smoker through the rest of the consultation flagged as a
smoker — on the single most important modifiable cardiac risk factor.

The contrast cases matter just as much in the other direction: "I don't smoke
but I chew gutkha" is the exact patient the smokeless question exists for.
"""

from __future__ import annotations

import pytest

from Memory_Layer.session_memory.state_extractor import extract_entities


def _chronic(text: str) -> list[str]:
    return extract_entities(text).chronic_conditions


class TestDenialsAreNotRecorded:
    @pytest.mark.parametrize("text", [
        "no i don't smoke",
        "I do not smoke",
        "never smoked",
        "I have never used tobacco",
        "no smoking, no gutkha",
        "I don't use tobacco",
    ])
    def test_denial_records_nothing(self, text):
        assert _chronic(text) == []


class TestPositivesStillRecorded:
    @pytest.mark.parametrize("text,expected", [
        ("I smoke 10 a day", "tobacco_use"),
        ("I smoke bidis", "tobacco_use"),
        ("I have 20 pack-years", "tobacco_use"),
        ("I chew gutkha every day", "smokeless_tobacco"),
        ("I cook on a chulha", "biomass_smoke"),
    ])
    def test_positive_is_kept(self, text, expected):
        assert expected in _chronic(text)

    def test_ex_smoker_is_still_recorded(self):
        """Quitting does not erase the risk — an ex-smoker must stay flagged."""
        assert "tobacco_use" in _chronic("I quit smoking 5 years ago")


class TestContrastEndsTheDenialScope:
    """The whole reason smokeless tobacco is asked about separately."""

    @pytest.mark.parametrize("text", [
        "I don't smoke but I chew gutkha",
        "I do not smoke, however I use khaini",
        "I don't smoke. I chew paan masala",
        "no cigarettes, although I take zarda",
    ])
    def test_smokeless_survives_a_smoking_denial(self, text):
        assert "smokeless_tobacco" in _chronic(text)
