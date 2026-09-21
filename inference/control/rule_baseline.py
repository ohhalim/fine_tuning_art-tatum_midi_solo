"""Keyword baseline for the same job, so the API has something to beat.

Deliberately dumb: substring matching and one step along an ordered scale. It
exists to answer "is a model actually needed here", and it is the fallback when
the API is unavailable.
"""

from __future__ import annotations

from dataclasses import replace

from inference.app.schemas import GenerationRequest

from .nl_router import FieldDecision, RoutingResult

DENSITY_SCALE = ("sparse", "medium", "dense")
ENERGY_SCALE = ("low", "mid", "high")

# Direction keywords per knob. Korean first: it is what the musician speaks.
_DOWN_DENSITY = ("성기", "듬성", "적게", "비워", "쉬어", "sparser", "sparse", "fewer", "less busy", "thin")
_UP_DENSITY = ("빽빽", "촘촘", "많이", "채워", "busier", "denser", "dense", "more notes", "fill")
_DOWN_ENERGY = ("조용", "여리", "약하게", "부드럽", "차분", "quieter", "softer", "calmer", "gentler", "quiet")
_UP_ENERGY = ("강하", "세게", "크게", "격렬", "louder", "stronger", "harder", "intense", "loud")

SECTION_WORDS = {
    "intro": ("인트로", "도입", "intro"),
    "build": ("빌드", "쌓", "고조", "build"),
    "breakdown": ("브레이크", "덜어", "breakdown"),
    "drop": ("드롭", "drop"),
}


def _step(scale: tuple[str, ...], current: str, direction: int) -> str:
    index = scale.index(current) if current in scale else len(scale) // 2
    return scale[max(0, min(len(scale) - 1, index + direction))]


def _direction(text: str, down: tuple[str, ...], up: tuple[str, ...]) -> int | None:
    hit_down = any(word in text for word in down)
    hit_up = any(word in text for word in up)
    if hit_down == hit_up:  # neither, or contradictory - hold
        return None
    return -1 if hit_down else 1


def route_with_rules(instruction: str, request: GenerationRequest) -> RoutingResult:
    text = instruction.lower()
    decisions: list[FieldDecision] = []
    updates: dict[str, str] = {}

    for field_name, scale, down, up in (
        ("density", DENSITY_SCALE, _DOWN_DENSITY, _UP_DENSITY),
        ("energy", ENERGY_SCALE, _DOWN_ENERGY, _UP_ENERGY),
    ):
        current = getattr(request, field_name)
        direction = _direction(text, down, up)
        if direction is None:
            decisions.append(FieldDecision(field_name, current, None, False, None, "no keyword match"))
            continue
        proposed = _step(scale, current, direction)
        if proposed == current:
            decisions.append(FieldDecision(field_name, current, proposed, False, None,
                                           "already at the end of the scale"))
            continue
        updates[field_name] = proposed
        decisions.append(FieldDecision(field_name, current, proposed, True, None, "keyword match"))

    current_section = request.section
    matched = [name for name, words in SECTION_WORDS.items() if any(w in text for w in words)]
    if len(matched) == 1 and matched[0] != current_section:
        updates["section"] = matched[0]
        decisions.append(FieldDecision("section", current_section, matched[0], True, None, "keyword match"))
    else:
        decisions.append(FieldDecision("section", current_section, None, False, None,
                                       "no unambiguous section keyword"))

    updated = replace(request, **updates) if updates else request
    updated.validate()
    return RoutingResult(request=updated, decisions=tuple(decisions), held=not updates)
