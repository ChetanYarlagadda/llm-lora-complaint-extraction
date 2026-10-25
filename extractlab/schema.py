"""The extraction target: a fixed JSON record per complaint narrative, its vocabulary, parser and grammar.

Every system in this project (LLM prompting, LoRA, classifiers, keyword rules) produces the same record::

    {"components": ["SERVICE BRAKES"], "crash": true, "fire": false, "injured": 1, "deaths": 0}

``components`` lists up to three component families (NHTSA lets the filer pick up to three components); the other
fields mirror NHTSA's crash, fire, injured and deaths fields. The canonical serialisation (vocabulary order, fixed
key order, ``json.dumps`` spacing) is what the LoRA model is trained to write and what constrained decoding allows.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Component families: NHTSA's top-level complaint components, with near-duplicates and rare ones merged.
# The gloss is shown to prompted models.
FAMILIES: dict[str, str] = {
    "AIR BAGS": "airbags, inflators, airbag warning light, occupant classification",
    "BACK OVER PREVENTION": "rearview camera, backup display, rear parking sensors",
    "ELECTRICAL SYSTEM": "12-volt battery, wiring, ignition, instrument cluster, infotainment, software, keys, driver-assist and self-driving software",
    "ENGINE": "engine and engine cooling, oil leaks or consumption, engine stalling or failure",
    "FORWARD COLLISION AVOIDANCE": "automatic emergency braking, forward collision warning, phantom braking",
    "FUEL/PROPULSION SYSTEM": "fuel tank, pump, lines and leaks; EV or hybrid traction battery, charging and propulsion",
    "LANE DEPARTURE": "lane keeping assist, lane departure warning, blind spot detection",
    "LATCHES/LOCKS/LINKAGES": "door, hood, trunk and tailgate latches, locks and handles",
    "LIGHTING": "headlights, taillights, turn signals, brake lights, interior lights",
    "POWER TRAIN": "transmission, gear shifting, drivetrain, axles, driveshaft, loss of drive power",
    "SEAT BELTS": "seat belts, buckles, pretensioners",
    "SEATS": "seats, seat frames, seat adjusters and heaters",
    "SERVICE BRAKES": "brakes, brake pedal, ABS, brake hold, parking brake",
    "STEERING": "steering wheel, power steering assist, steering column and linkage",
    "STRUCTURE": "body, frame, subframe, hood, doors, pillars, bumpers, trim, rust-through",
    "SUSPENSION": "suspension, control arms, ball joints, struts, springs",
    "VEHICLE SPEED CONTROL": "accelerator pedal, cruise control, unintended acceleration",
    "VISIBILITY": "windshield, wipers, mirrors, windows, sunroof or moonroof, defroster and HVAC",
    "WHEELS AND TIRES": "wheels, wheel studs and nuts, tires",
    "UNKNOWN OR OTHER": "anything else (child seats, equipment, stability control, hitches) or not identifiable",
}
FAMILY_NAMES: list[str] = list(FAMILIES)
OTHER = "UNKNOWN OR OTHER"
MAX_COMPONENTS = 3

# NHTSA top-level component name -> family (longest matching prefix wins; anything unmatched -> OTHER).
_PREFIX_TO_FAMILY: dict[str, str] = {
    "AIR BAGS": "AIR BAGS",
    "BACK OVER PREVENTION": "BACK OVER PREVENTION",
    "ELECTRICAL SYSTEM": "ELECTRICAL SYSTEM",
    "ENGINE": "ENGINE",
    "EXTERIOR LIGHTING": "LIGHTING",
    "INTERIOR LIGHTING": "LIGHTING",
    "FORWARD COLLISION AVOIDANCE": "FORWARD COLLISION AVOIDANCE",
    "FUEL/PROPULSION SYSTEM": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM": "FUEL/PROPULSION SYSTEM",
    "HYBRID PROPULSION SYSTEM": "FUEL/PROPULSION SYSTEM",
    "LANE DEPARTURE": "LANE DEPARTURE",
    "LATCHES/LOCKS/LINKAGES": "LATCHES/LOCKS/LINKAGES",
    "POWER TRAIN": "POWER TRAIN",
    "SEAT BELTS": "SEAT BELTS",
    "SEATS": "SEATS",
    "SERVICE BRAKES": "SERVICE BRAKES",
    "PARKING BRAKE": "SERVICE BRAKES",
    "STEERING": "STEERING",
    "STRUCTURE": "STRUCTURE",
    "SUSPENSION": "SUSPENSION",
    "VEHICLE SPEED CONTROL": "VEHICLE SPEED CONTROL",
    "VISIBILITY": "VISIBILITY",
    "WHEELS": "WHEELS AND TIRES",
    "TIRES": "WHEELS AND TIRES",
}

FIELDS = ["components", "crash", "fire", "injured", "deaths"]
BINARY_FIELDS = ["crash", "fire", "injured", "deaths"]  # counts are scored as "any" (> 0) for F1


def component_family(component: str) -> str:
    """Map an NHTSA component description (``TOP:SUB:...``) to one of the 20 families."""
    top = component.split(":", 1)[0].strip().upper()
    matches = [p for p in _PREFIX_TO_FAMILY if top.startswith(p)]
    return _PREFIX_TO_FAMILY[max(matches, key=len)] if matches else OTHER


def canonical_components(names: list[str]) -> list[str]:
    """Distinct families in vocabulary order (at most three)."""
    seen = {n for n in names if n in FAMILIES}
    return [f for f in FAMILY_NAMES if f in seen][:MAX_COMPONENTS]


class ComplaintRecord(BaseModel):
    """The validated extraction output."""

    model_config = ConfigDict(extra="forbid")

    components: list[Literal[tuple(FAMILY_NAMES)]] = Field(default_factory=list, max_length=MAX_COMPONENTS)  # type: ignore[valid-type]
    crash: bool
    fire: bool
    injured: int = Field(ge=0, le=99)
    deaths: int = Field(ge=0, le=99)

    @field_validator("components")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        return canonical_components(v)

    def to_json(self) -> str:
        """Canonical serialisation (the LoRA training target)."""
        return json.dumps({"components": self.components, "crash": self.crash, "fire": self.fire,
                           "injured": self.injured, "deaths": self.deaths})

    def as_dict(self) -> dict:
        return {"components": list(self.components), "crash": self.crash, "fire": self.fire,
                "injured": self.injured, "deaths": self.deaths}


EMPTY = {"components": [], "crash": False, "fire": False, "injured": 0, "deaths": 0}

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse_output(text: str) -> tuple[dict | None, str]:
    """Parse and validate a model reply. Returns (record dict or None, error category or "").

    A Markdown code fence around the JSON is tolerated; anything else (prose, a second object, unknown keys or
    component names, booleans as strings) makes the reply invalid. ``strict=True`` stops Pydantic from coercing
    "true" or 1 into booleans.
    """
    m = _FENCE.match(text)
    body = m.group(1) if m else text.strip()
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None, "not JSON"
    if not isinstance(obj, dict):
        return None, "not an object"
    try:
        rec = ComplaintRecord.model_validate(obj, strict=True)
    except ValidationError as exc:
        kinds = {e["type"] for e in exc.errors()}
        if "missing" in kinds:
            return None, "missing field"
        if "extra_forbidden" in kinds:
            return None, "extra field"
        if "literal_error" in kinds:
            return None, "unknown component"
        return None, "wrong type or range"
    return rec.as_dict(), ""


def json_schema() -> dict:
    """JSON schema for Ollama structured outputs (every field required, components restricted to the vocabulary)."""
    return {
        "type": "object",
        "properties": {
            "components": {"type": "array", "items": {"type": "string", "enum": FAMILY_NAMES}, "maxItems": MAX_COMPONENTS},
            "crash": {"type": "boolean"},
            "fire": {"type": "boolean"},
            "injured": {"type": "integer", "minimum": 0},
            "deaths": {"type": "integer", "minimum": 0},
        },
        "required": FIELDS,
    }


def output_regex() -> str:
    """Regular expression of every canonical serialisation, used for token-level constrained decoding.

    Components may repeat or come out of order (they are de-duplicated and sorted when parsed), at most three.
    """
    name = "(?:" + "|".join(re.escape(f) for f in sorted(FAMILY_NAMES, key=len, reverse=True)) + ")"
    count = "(?:0|[1-9][0-9]?)"
    return (r'\{"components": \[(?:"' + name + r'"(?:, "' + name + r'"){0,2})?\], '
            r'"crash": (?:true|false), "fire": (?:true|false), '
            r'"injured": ' + count + r', "deaths": ' + count + r'\}')
