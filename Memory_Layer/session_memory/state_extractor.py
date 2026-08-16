"""
state_extractor.py
──────────────────
Updated state extractor to handle chronic conditions, allergies, and persistence
of previous concerns for the Enervera memory layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .models import Message, RiskLevel, Role, SessionMemory, StructuredState


# ============================================================================
# Heuristic Pattern Registry
# ============================================================================

# NOTE ON SCOPE (cardiology deployment)
# The LLM analyzer does the primary entity extraction and merges via
# merge_analysis_entities; this regex layer is defence-in-depth for no-LLM /
# analyzer-failure paths. General-medicine terms are retained because patients
# volunteer them as comorbidity context.

SYMPTOM_PATTERNS: dict[str, list[str]] = {
    # ── Cardiac ─────────────────────────────────────────────────────────────
    "chest_pain":         [r"\bchest pain\b", r"\bchest tightness\b", r"\bchest heaviness\b",
                           r"\bchest pressure\b", r"\bseene mein dard\b",
                           r"\bpain in (my )?chest\b", r"\bangina\b"],
    "radiating_pain":     [r"\bpain.{0,30}\b(left arm|right arm|jaw|shoulder|back)\b",
                           r"\bradiat\w+\b"],
    "palpitations":       [r"\bpalpitation(s)?\b", r"\bheart (racing|pounding|fluttering)\b",
                           r"\bfluttering\b", r"\bskipped beat(s)?\b", r"\birregular heartbeat\b",
                           r"\bdhadkan\b"],
    "exertional_dyspnoea":[r"\bbreathless.{0,25}\b(walking|climbing|exertion|stairs)\b",
                           r"\bshortness of breath.{0,25}\b(walking|climbing|exertion)\b"],
    "orthopnoea":         [r"\bcan'?t lie flat\b", r"\bcannot lie flat\b", r"\borthopn?oea\b",
                           r"\b(two|three|2|3) pillows?\b", r"\bprop(ped)? up\b"],
    "pnd":                [r"\bwake up (gasping|breathless)\b",
                           r"\bparoxysmal nocturnal dyspn?oea\b"],
    "ankle_swelling":     [r"\b(ankle|leg|feet|foot|pedal) swelling\b", r"\bswollen (ankles?|legs?|feet)\b",
                           r"\b(o)?edema\b"],
    "syncope":            [r"\bfaint(ed|ing)?\b", r"\bblack(ed)? ?out\b", r"\bsyncope\b",
                           r"\bpassed out\b", r"\bcollapsed\b"],
    "dizziness":          [r"\bdizzy\b", r"\bdizziness\b", r"\blight ?headed\b", r"\bgiddy\b"],
    "diaphoresis":        [r"\bcold sweat(s|ing)?\b", r"\bsweating\b", r"\bclammy\b",
                           r"\bdiaphore\w+\b"],
    "claudication":       [r"\b(calf|leg) pain.{0,25}\bwalking\b", r"\bclaudication\b"],
    "exercise_intolerance":[r"\bcan'?t walk\b", r"\bget tired (quickly|easily)\b",
                           r"\breduced (exercise|activity)\b"],

    # ── General / systemic ──────────────────────────────────────────────────
    "fever":              [r"\bfever\b", r"\bhigh temperature\b", r"\btemperature\b"],
    "chills":             [r"\bchill(s|ing)?\b", r"\bshiver(ing)?\b"],
    "sore_throat":        [r"\bsore throat\b", r"\bthroat pain\b", r"\bthroat ache\b"],
    "cough":              [r"\bcough(ing)?\b"],
    "shortness_of_breath":[r"\bshortness of breath\b", r"\bbreathing difficult\b", r"\bcan'?t breathe\b"],
    "chest_pain":         [r"\bchest pain\b", r"\bchest tightness\b"],
    "headache":           [r"\bheadache\b", r"\bhead pain\b"],
    "fatigue":            [r"\bfatigue\b", r"\btired\b", r"\bexhausted\b"],
    "nausea":             [r"\bnausea\b", r"\bfeeling sick\b"],
    "dizziness":          [r"\bdizzy\b", r"\bdizziness\b"],
}

# Distinguishing between acute conditions and chronic conditions
CHRONIC_PATTERNS: dict[str, list[str]] = {
    # ── Chronic cardiovascular ──────────────────────────────────────────────
    "coronary_artery_disease":[r"\bcoronary artery disease\b", r"\bcad\b", r"\bischa?emic heart\b",
                               r"\bihd\b", r"\bblockage(s)? in (the )?heart\b"],
    "heart_failure":      [r"\bheart failure\b", r"\bchf\b", r"\bcardiac failure\b",
                           r"\bweak heart\b", r"\blow ejection fraction\b", r"\blow ef\b"],
    "atrial_fibrillation":[r"\batrial fibrillation\b", r"\baf\b(?= diagnos)", r"\bafib\b"],
    "arrhythmia":         [r"\barrhythmia\b", r"\birregular rhythm\b"],
    "cardiomyopathy":     [r"\bcardiomyopathy\b", r"\bdcm\b", r"\bhcm\b"],
    "valve_disease":      [r"\bvalve (disease|problem|replacement)\b", r"\bmitral stenosis\b",
                           r"\baortic stenosis\b", r"\bregurgitation\b"],
    "rheumatic_heart":    [r"\brheumatic heart\b", r"\brhd\b"],
    "dyslipidaemia":      [r"\bhigh cholesterol\b", r"\bdyslipid\w+\b", r"\bhigh (ldl|triglycerides)\b"],
    "prior_stent":        [r"\bstent(s|ing)?\b", r"\bangioplasty\b", r"\bptca\b"],
    "prior_bypass":       [r"\bbypass\b", r"\bcabg\b", r"\bopen heart surgery\b"],
    "pacemaker":          [r"\bpacemaker\b", r"\bicd\b"],

    # ── Tobacco and combustion exposure ─────────────────────────────────────
    # Smoking is a top-tier modifiable cardiovascular risk factor and was
    # previously captured NOWHERE in this service — not here, not in the
    # analyzer hints, not in any prompt layer. A symptomatic angina case went
    # through triage without it ever being asked.
    #
    # These keys deliberately do NOT try to separate current from ex-smoker.
    # "quit smoking" contains "smoking", and encoding that distinction in
    # regex produces false precision; the LLM analyzer does the real extraction
    # and the exposure layer asks the question properly. What this layer
    # guarantees is that tobacco is FLAGGED and survives in state.
    "tobacco_use":        [r"\bsmokes?\b", r"\bsmoking\b", r"\bsmoker\b",
                           r"\bcigarettes?\b", r"\bpack[- ]years?\b",
                           r"\bbi?dis?\b", r"\bbeedis?\b",
                           r"\bhookah\b", r"\bhuqqa\b", r"\bshisha\b"],
    # India-specific: a patient who says "no" to "do you smoke?" may chew daily.
    "smokeless_tobacco":  [r"\bgutkha?\b", r"\bkhaini\b", r"\bzarda\b",
                           r"\bpaan masala\b", r"\bchewing tobacco\b",
                           r"\bsmokeless tobacco\b", r"\btobacco (paan|pouch)\b"],
    "secondhand_smoke":   [r"\bsecond[- ]?hand smoke\b", r"\bpassive smok\w+\b"],
    # Indoor biomass can exceed Delhi's outdoor PM2.5 peak, and the ambient
    # air-quality reading is completely blind to it.
    "biomass_smoke":      [r"\bchul+ha\b", r"\bchoolha\b", r"\bcow ?dung\b",
                           r"\bwood (stove|fire|smoke)\b", r"\bbiomass\b",
                           r"\bkerosene stove\b", r"\bcooking smoke\b"],

    # ── General comorbidities ───────────────────────────────────────────────
    "diabetes":           [r"\bdiabetes\b", r"\bdiabetic\b"],
    "hypertension":       [r"\bhypertension\b", r"\bhigh blood pressure\b", r"\bhigh bp\b"],
    "asthma":             [r"\basthma\b", r"\basthmatic\b"],
    "heart_disease":      [r"\bheart disease\b", r"\bcardiac issue\b"],
    "thyroid":            [r"\bthyroid\b"],
    "arthritis":          [r"\barthritis\b", r"\bjoint pain\b"],
}

CONDITION_PATTERNS: dict[str, list[str]] = {
    # ── Acute cardiac ───────────────────────────────────────────────────────
    "myocardial_infarction":[r"\bheart attack\b", r"\bmyocardial infarction\b", r"\bmi\b(?= last)",
                             r"\bstemi\b", r"\bnstemi\b"],
    "unstable_angina":    [r"\bunstable angina\b", r"\bangina at rest\b"],
    "pericarditis":       [r"\bpericarditis\b"],
    "endocarditis":       [r"\bendocarditis\b"],
    "dvt":                [r"\bdvt\b", r"\bdeep vein thrombosis\b", r"\bclot in (the )?leg\b"],
    "pulmonary_embolism": [r"\bpulmonary embolism\b", r"\bclot in (the )?lung\b"],
    "hypertensive_crisis":[r"\bhypertensive (crisis|emergency|urgency)\b", r"\bvery high bp\b"],

    # ── General ─────────────────────────────────────────────────────────────
    "flu":                [r"\bflu\b", r"\binfluenza\b"],
    "strep_throat":       [r"\bstrep throat\b"],
    "covid":              [r"\bcovid\b", r"\bcoronavirus\b"],
    "infection":          [r"\binfection\b", r"\binfected\b"],
    "migraine":           [r"\bmigraine\b"],
}

ALLERGY_PATTERNS: dict[str, list[str]] = {
    "penicillin":    [r"\ballergic to penicillin\b", r"\bpenicillin allergy\b"],
    "pollen":        [r"\bpollen\b", r"\bhay fever\b"],
    "dust":          [r"\bdust allergy\b", r"\ballergic to dust\b"],
    "peanuts":       [r"\bpeanut allergy\b", r"\ballergic to peanuts\b"],
    "shellfish":     [r"\bshellfish allergy\b"],
    "statin_intolerance": [r"\bstatin (allergy|intoleran\w*)\b", r"\bcan'?t tolerate statins?\b"],
    "aspirin_allergy":    [r"\ballergic to (aspirin|nsaids?)\b", r"\baspirin allergy\b"],
    "sulfa":              [r"\bsulfa (allergy|drugs?)\b", r"\ballergic to sulfa\b"],
}

DRUG_PATTERNS: dict[str, list[str]] = {
    # ── Antiplatelets / anticoagulants ──────────────────────────────────────
    "aspirin_cardiac": [r"\becosprin\b", r"\bdisprin\b", r"\blow ?dose aspirin\b"],
    "clopidogrel":     [r"\bclopidogrel\b", r"\bplavix\b", r"\bclopilet\b"],
    "ticagrelor":      [r"\bticagrelor\b", r"\bbrilinta\b"],
    "warfarin":        [r"\bwarfarin\b", r"\bacitrom\b", r"\bnicoumalone\b"],
    "apixaban":        [r"\bapixaban\b", r"\beliquis\b"],
    "rivaroxaban":     [r"\brivaroxaban\b", r"\bxarelto\b"],
    "dabigatran":      [r"\bdabigatran\b", r"\bpradaxa\b"],
    # ── Statins / lipids ────────────────────────────────────────────────────
    "atorvastatin":    [r"\batorvastatin\b", r"\batorva\b", r"\blipitor\b"],
    "rosuvastatin":    [r"\brosuvastatin\b", r"\brosuvas\b", r"\bcrestor\b"],
    # ── Beta blockers / RAAS / CCB ──────────────────────────────────────────
    "metoprolol":      [r"\bmetoprolol\b", r"\bmetolar\b"],
    "bisoprolol":      [r"\bbisoprolol\b", r"\bconcor\b"],
    "carvedilol":      [r"\bcarvedilol\b"],
    "ramipril":        [r"\bramipril\b", r"\bcardace\b"],
    "enalapril":       [r"\benalapril\b"],
    "telmisartan":     [r"\btelmisartan\b", r"\btelma\b"],
    "losartan":        [r"\blosartan\b", r"\blosar\b"],
    "amlodipine":      [r"\bamlodipine\b", r"\bamlong\b", r"\bamlopres\b"],
    # ── Diuretics / others ──────────────────────────────────────────────────
    "furosemide":      [r"\bfurosemide\b", r"\bfrusemide\b", r"\blasix\b"],
    "torsemide":       [r"\btorsemide\b", r"\bdytor\b"],
    "spironolactone":  [r"\bspironolactone\b", r"\baldactone\b"],
    "nitrate":         [r"\bsorbitrate\b", r"\bisosorbide\b", r"\bnitroglycerin\b", r"\bgtn\b",
                        r"\bnitrate(s)?\b"],
    "digoxin":         [r"\bdigoxin\b", r"\blanoxin\b"],
    "ivabradine":      [r"\bivabradine\b"],
    "sglt2":           [r"\bdapagliflozin\b", r"\bempagliflozin\b", r"\bsglt2\b"],
    # ── General ─────────────────────────────────────────────────────────────
    "paracetamol":   [r"\bparacetamol\b", r"\bacetaminophen\b", r"\btylenol\b"],
    "ibuprofen":     [r"\bibuprofen\b", r"\badvil\b", r"\bnurofen\b"],
    "aspirin":       [r"\baspirin\b"],
    "insulin":       [r"\binsulin\b"],
    "amoxicillin":   [r"\bamoxicillin\b"],
}

SEVERITY_PATTERNS: dict[str, list[str]] = {
    "mild":     [r"\bmild\b", r"\bslight\b"],
    "moderate": [r"\bmoderate\b", r"\bmedium\b"],
    "severe":   [r"\bsevere\b", r"\bextreme\b", r"\bintense\b", r"\bvery bad\b"],
}

DURATION_RE = re.compile(
    r"(?:for|since|over|past|last)\s+"
    r"(\d+\s+(?:second|minute|hour|day|week|month|year)s?|yesterday|this morning)",
    re.IGNORECASE,
)

AGE_RE  = re.compile(r"\b(\d{1,3})\s*(?:year(?:s)?\s*old|y\.?o\.?)\b", re.IGNORECASE)
SEX_RE  = re.compile(r"\b(male|female|man|woman)\b", re.IGNORECASE)

SEX_NORMALISE = {"man": "male", "woman": "female"}

# ── Name extraction ────────────────────────────────────────────────────────
# We pull a first name when the patient explicitly introduces themselves. The
# answer prompt uses it to address the user naturally instead of as "patient".
#
# High-confidence patterns first — these are explicit declarations and almost
# never produce false positives.
_NAME_EXPLICIT_RES: list[re.Pattern[str]] = [
    re.compile(r"\bmy name is ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bthe name'?s ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bname'?s ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bcall me ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bthis is ([A-Z][a-zA-Z'\-]{1,30})(?:\s+speaking|\s+here|\s*[,.])"),
    re.compile(r"\bi go by ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
]

# Lower-confidence: "I am X" / "I'm X". Only trust if X looks like a name —
# capitalised in the original text AND not a common adjective / state word.
_NAME_SOFT_RE = re.compile(r"\b[Ii]\s*'?\s*[am]{1,2}\s+([A-Z][a-zA-Z'\-]{1,30})\b")

# Common words that can follow "I'm" / "I am" but are NOT names. Lowercased.
_NAME_STOPWORDS: frozenset[str] = frozenset({
    # states / feelings
    "sick", "tired", "fine", "ok", "okay", "good", "bad", "well", "great",
    "happy", "sad", "worried", "scared", "confused", "anxious", "depressed",
    "stressed", "exhausted", "hungry", "thirsty", "dizzy", "nauseous", "dying",
    "fasting", "bleeding", "burning", "shaking", "freezing",
    # statuses
    "married", "single", "pregnant", "diabetic", "allergic", "asthmatic",
    "hypertensive", "vegetarian", "vegan", "lost", "ready", "back", "done",
    "late", "early", "here", "there", "home", "outside", "indoors",
    # progressive verbs after "I'm"
    "having", "feeling", "going", "trying", "looking", "doing", "taking",
    "thinking", "wondering", "asking", "calling", "writing", "experiencing",
    "suffering", "noticing", "starting", "ending", "drinking", "eating",
    # other common
    "afraid", "unsure", "unable", "old", "young", "new", "sorry", "sure",
    "really", "always", "never", "still", "just", "also", "very",
})


def _extract_name(text: str) -> str | None:
    """
    Return the first sensible name found in `text`, or None.

    Prefers explicit declarations ("my name is X", "call me X") before the
    softer "I'm X" pattern. Soft matches are filtered through a stopword list
    so phrases like "I'm sick" / "I'm Diabetic" never produce a "name".
    """
    for pat in _NAME_EXPLICIT_RES:
        m = pat.search(text)
        if m:
            return _format_name(m.group(1))

    m = _NAME_SOFT_RE.search(text)
    if m:
        candidate = m.group(1)
        if candidate.lower() not in _NAME_STOPWORDS:
            return _format_name(candidate)
    return None


def _format_name(raw: str) -> str:
    """Normalise to Title-Case, preserving internal apostrophes and hyphens."""
    return "-".join(part[:1].upper() + part[1:].lower() for part in raw.split("-"))

# ============================================================================
# Helpers
# ============================================================================

# Keys where a DENIAL must not be recorded as a positive finding. "no i don't
# smoke" matched \bsmoke\b and stored tobacco_use in clinical state, which would
# have carried a non-smoker through the rest of the consultation flagged as a
# smoker — the opposite of the truth, on the single most important modifiable
# cardiac risk factor.
#
# Scoped to tobacco rather than applied globally: the LLM analyzer owns negation
# properly (it has a `negated` field), and widening this cheap regex layer into
# general negation handling would be false precision.
_NEGATED_KEYS: frozenset[str] = frozenset({
    "tobacco_use", "smokeless_tobacco", "secondhand_smoke", "biomass_smoke",
})

# A denial cue close in front of the term. "quit"/"stopped" are deliberately
# ABSENT — an ex-smoker still carries risk and must stay recorded.
# A contrast word ENDS the denial's scope: in "I don't smoke but I chew gutkha"
# the denial covers smoking only, and the gutkha — the whole reason this service
# asks about smokeless tobacco separately — must still be recorded.
_DENIAL_RE = re.compile(
    r"\b(no|not|never|non|none|dont|don't|doesn't|does not|didn't|did not|"
    r"haven't|have not|nor)\b"
    r"(?:(?!\b(?:but|however|though|although|except)\b)[^.;!?]){0,24}$",
    re.IGNORECASE,
)


def _is_denied(text_lower: str, pattern: str) -> bool:
    """True when every occurrence of `pattern` sits behind a denial cue."""
    matches = list(re.finditer(pattern, text_lower))
    if not matches:
        return False
    return all(_DENIAL_RE.search(text_lower[:m.start()]) for m in matches)


def _match_patterns(text: str, pattern_dict: dict[str, list[str]]) -> list[str]:
    found: list[str] = []
    lower = text.lower()
    for name, patterns in pattern_dict.items():
        for pat in patterns:
            if re.search(pat, lower):
                if name in _NEGATED_KEYS and _is_denied(lower, pat):
                    continue
                found.append(name)
                break
    return found

def _extract_demographics(text: str) -> dict[str, Any]:
    demo: dict[str, Any] = {}
    age_m = AGE_RE.search(text)
    if age_m: demo["age"] = int(age_m.group(1))
    sex_m = SEX_RE.search(text)
    if sex_m:
        val = sex_m.group(1).lower()
        demo["sex"] = SEX_NORMALISE.get(val, val)
    name = _extract_name(text)
    if name:
        demo["name"] = name
    return demo

def _deduplicate(lst: list[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in lst if not (x in seen or seen.add(x))]

# ============================================================================
# State Extraction Logic
# ============================================================================

@dataclass
class RawEntities:
    symptoms:           list[str] = field(default_factory=list)
    conditions:         list[str] = field(default_factory=list)
    chronic_conditions: list[str] = field(default_factory=list)
    allergies:          list[str] = field(default_factory=list)
    drugs:              list[str] = field(default_factory=list)
    severity:           list[str] = field(default_factory=list)
    duration:           list[str] = field(default_factory=list)
    demographics:       dict[str, Any] = field(default_factory=dict)
    preferences:        dict[str, Any] = field(default_factory=dict)
    risk_level:         RiskLevel = RiskLevel.NONE

    def all_named_entities(self) -> list[str]:
        """Flat list of all recognised medical terms for discussed_entities."""
        return self.symptoms + self.conditions + self.drugs + self.chronic_conditions + self.allergies

def extract_entities(text: str, message: Message | None = None) -> RawEntities:
    symptoms   = _match_patterns(text, SYMPTOM_PATTERNS)
    conditions = _match_patterns(text, CONDITION_PATTERNS)
    chronic    = _match_patterns(text, CHRONIC_PATTERNS)
    allergies  = _match_patterns(text, ALLERGY_PATTERNS)
    drugs      = _match_patterns(text, DRUG_PATTERNS)
    severity   = _match_patterns(text, SEVERITY_PATTERNS)
    
    duration = [m.group(0).strip() for m in DURATION_RE.finditer(text)]
    demo = _extract_demographics(text)

    risk = RiskLevel.NONE
    if message and message.risk_level:
        risk = message.risk_level
    elif set(symptoms) & {"chest_pain", "shortness_of_breath"}:
        risk = RiskLevel.CRITICAL

    return RawEntities(
        symptoms=symptoms,
        conditions=conditions,
        chronic_conditions=chronic,
        allergies=allergies,
        drugs=drugs,
        severity=severity,
        duration=duration,
        demographics=demo,
        risk_level=risk
    )

def update_preferences(state: StructuredState, patch: RawEntities) -> dict[str, Any]:
    merged = dict(state.preferences or {})
    for key, val in patch.preferences.items():
        merged[key] = val
    return merged

def merge_state(existing: StructuredState, patch: RawEntities) -> StructuredState:
    data = existing.model_copy(deep=True)

    data.symptoms = _deduplicate(data.symptoms + patch.symptoms)
    data.conditions = _deduplicate(data.conditions + patch.conditions)
    data.chronic_conditions = _deduplicate(data.chronic_conditions + patch.chronic_conditions)
    data.allergies = _deduplicate(data.allergies + patch.allergies)
    data.drugs = _deduplicate(data.drugs + patch.drugs)
    data.severity = _deduplicate(data.severity + patch.severity)
    data.duration = _deduplicate(data.duration + patch.duration)

    for k, v in patch.demographics.items():
        data.demographics[k] = v

    # Preferences merge
    data.preferences = update_preferences(data, patch)

    # Maintain a history of concerns for context-aware RAG
    if patch.symptoms:
        data.previous_concerns = _deduplicate(data.previous_concerns + patch.symptoms)

    # Risk only escalates
    risk_order = ["none", "low", "medium", "high", "critical"]
    patch_risk = patch.risk_level.value if hasattr(patch.risk_level, "value") else str(patch.risk_level)
    existing_risk = data.risk_level.value if hasattr(data.risk_level, "value") else str(data.risk_level)

    if risk_order.index(patch_risk.lower()) > risk_order.index(existing_risk.lower()):
        data.risk_level = patch.risk_level

    data.discussed_entities = _deduplicate(
        data.discussed_entities + patch.all_named_entities()
    )

    return data


def extract_state(session: SessionMemory, message: Message) -> StructuredState:
    if message.role != Role.USER:
        return session.state

    raw = extract_entities(message.content, message)
    updated = merge_state(session.state, raw)

    if message.query_type:
        updated.active_task = message.query_type
        updated.last_intent = message.query_type

    return updated


def _clean_entity_list(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(v).strip().lower() for v in values if str(v).strip()]


def _drop_negated(items: list[str], negated: list[str]) -> list[str]:
    """Remove any item that contains a negated finding (e.g. negated 'fever'
    drops 'fever' and 'high fever')."""
    return [x for x in items if not any(n in str(x).strip().lower() for n in negated)]


def merge_analysis_entities(
    state: StructuredState, analysis: dict[str, Any] | None
) -> StructuredState:
    """
    Fold the gatekeeper analyzer's LLM-extracted ``medical_entities`` into the
    session state — the reliable extraction path.

    The regex extractor under-captures (it misses free-text symptoms like
    "watery eyes", most durations, and measured severities), so the analyzer's
    per-turn LLM extraction is the trustworthy signal for "what has the patient
    already told us". This keeps conversation state accurate so the answer model
    never re-asks and can consolidate on time. Also applies NEGATIONS: findings
    the patient explicitly denied ("no fever", "no swelling") are removed from
    state so they aren't carried as active symptoms. Idempotent + deduplicated;
    a no-op when there's nothing to add.
    """
    entities = (analysis or {}).get("medical_entities") or {}

    patch = RawEntities(
        symptoms=_clean_entity_list(entities.get("symptoms")),
        drugs=_clean_entity_list(entities.get("drugs")),
        conditions=_clean_entity_list(entities.get("conditions")),
        allergies=_clean_entity_list(entities.get("allergies")),
        duration=_clean_entity_list(entities.get("duration")),
        severity=_clean_entity_list(entities.get("severity")),
    )
    negated = _clean_entity_list(entities.get("negated"))

    if not (patch.all_named_entities() or patch.duration or patch.severity or negated):
        return state

    merged = merge_state(state, patch)
    if negated:
        merged = merged.model_copy(deep=True)
        merged.symptoms = _drop_negated(merged.symptoms, negated)
        merged.conditions = _drop_negated(merged.conditions, negated)
        merged.previous_concerns = _drop_negated(merged.previous_concerns, negated)
    return merged
