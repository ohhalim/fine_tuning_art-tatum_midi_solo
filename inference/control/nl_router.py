"""Map a spoken performance instruction onto the request knobs we already have.

"더 성기게", "조금 조용히" -> ``density``/``energy``/``section`` on a
``GenerationRequest``. Offline only: this calls a network service, so it must
never run on the MIDI callback or the scheduler thread. Route it between takes,
not inside one.

Why Choice and not Score
------------------------
TypeSafe's own jaggedness notes for jev-1.13 say the model "is not a
calculator", "does not count reliably", and "cannot reliably judge whether two
values are near each other". Asking it for a number would sit squarely in that
weakness. Our knobs happen to be small closed label sets already, so every
question here is a Choice over those exact labels and no arithmetic is asked of
the model.

What this must not become
-------------------------
Not a music-quality judge and not a safety check. Jev takes text only - no
audio, no MIDI - so it has no view of what was played. ``validate_generated_token_block``
and ``build_scheduled_midi_block`` stay the only authorities on whether a block
is playable.

The adapter deliberately speaks plain dicts rather than importing the vendor
SDK, so the request shape and the hold logic are both testable with no network,
no API key, and no dependency added to the project.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from inference.app.schemas import (
    VALID_DENSITIES,
    VALID_ENERGIES,
    VALID_SECTIONS,
    GenerationRequest,
)

MODEL = "jev-latest"
API_URL = "https://api.typesafe.ai/v1/systemone"
API_KEY_ENV = "TYPESAFE_API_KEY"

# TypeSafe documents confidence as "0 to 1", suggests <0.5 as "genuinely
# unsure", and >0.9 before acting unattended on high-stakes operations. A
# performance knob is low-stakes and reversible, so 0.60 sits between the two;
# it is a starting point to tune against observed results, not a measured value.
DEFAULT_CONFIDENCE_FLOOR = 0.60

# Ordered so a caller can render them and so "unchanged" reads as a real answer
# rather than a missing one. Every question offers an explicit no-op choice,
# because the model is documented to answer "the question you wrote, not the one
# you meant": without it, "play louder" would be forced to also pick a density.
UNCHANGED = "unchanged"

FIELD_CRITERIA: dict[str, dict[str, str]] = {
    "density": {
        "sparse": "Play fewer notes, leave more space, thin it out",
        "medium": "An ordinary amount of notes, neither thin nor busy",
        "dense": "Play more notes, fill the space, busier",
        UNCHANGED: "The instruction says nothing about how many notes to play",
    },
    "energy": {
        "low": "Quieter, softer, calmer, more relaxed",
        "mid": "An ordinary intensity, neither soft nor forceful",
        "high": "Louder, stronger, more intense, more driving",
        UNCHANGED: "The instruction says nothing about intensity or volume",
    },
    "section": {
        "intro": "The opening of a piece, setting up",
        "build": "Rising towards something, gathering tension",
        "breakdown": "Stripped back, pulling away, a lull",
        "drop": "The main event, the peak of the piece",
        UNCHANGED: "The instruction says nothing about which section this is",
    },
}

_ALLOWED: dict[str, set[str]] = {
    "density": set(VALID_DENSITIES),
    "energy": set(VALID_ENERGIES),
    "section": set(VALID_SECTIONS),
}


@dataclass(frozen=True)
class FieldDecision:
    """One knob's outcome, including why it was left alone."""

    field: str
    current: str
    proposed: str | None
    applied: bool
    confidence: float | None
    reason: str
    probabilities: Mapping[str, float] | None = None


@dataclass(frozen=True)
class RoutingResult:
    request: GenerationRequest
    decisions: tuple[FieldDecision, ...]
    held: bool
    error: str | None = None
    usage: Mapping[str, Any] | None = None

    @property
    def changed_fields(self) -> tuple[str, ...]:
        return tuple(d.field for d in self.decisions if d.applied)


def build_request_payload(
    instruction: str,
    request: GenerationRequest,
    *,
    fields: tuple[str, ...] = ("density", "energy", "section"),
    model: str = MODEL,
) -> dict[str, Any]:
    """Build the exact JSON body for POST ``/v1/systemone``.

    The state carries the instruction *and* the current knob values, because
    everyday instructions are relative ("sparser" means sparser than what it is
    now). Nothing else goes in: accuracy is documented to fall "as the state
    grows with content unrelated" to the question, and this keeps private
    performance data out of the request entirely.
    """
    if not instruction.strip():
        raise ValueError("instruction must not be blank")
    unknown = [f for f in fields if f not in FIELD_CRITERIA]
    if unknown:
        raise ValueError(f"unknown fields: {unknown}")

    return {
        "model": model,
        "state": {
            "instruction": instruction,
            "current_settings": {f: getattr(request, f) for f in fields},
        },
        "questions": {
            f: {
                "type": "choice",
                "instructions": (
                    f"The musician said this while playing. What should '{f}' become? "
                    f"It is currently '{getattr(request, f)}'. "
                    f"Choose '{UNCHANGED}' if the instruction is not about {f}."
                ),
                "criteria": FIELD_CRITERIA[f],
            }
            for f in fields
        },
    }


def interpret_response(
    payload: Mapping[str, Any],
    request: GenerationRequest,
    *,
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR,
) -> RoutingResult:
    """Turn an API response into knob changes, holding whenever unsure.

    Holds on: low confidence, an explicit ``unchanged``, a label outside the
    schema's allowed set, a malformed answer, or a value equal to the current
    one. A held field keeps what it had; the request is never left invalid.
    """
    answers = payload.get("answers")
    if not isinstance(answers, Mapping):
        return RoutingResult(request, (), held=True, error="response has no answers mapping")

    decisions: list[FieldDecision] = []
    updates: dict[str, str] = {}
    for field_name, answer in answers.items():
        current = getattr(request, field_name, None)
        if field_name not in _ALLOWED or current is None:
            decisions.append(FieldDecision(field_name, str(current), None, False, None,
                                           "field is not a routable knob"))
            continue
        if not isinstance(answer, Mapping):
            decisions.append(FieldDecision(field_name, current, None, False, None,
                                           "answer is not an object"))
            continue

        choice = answer.get("choice")
        raw_confidence = answer.get("confidence")
        confidence = (
            float(raw_confidence)
            if isinstance(raw_confidence, (int, float)) and not isinstance(raw_confidence, bool)
            else None
        )
        probabilities = answer.get("probabilities")
        probabilities = probabilities if isinstance(probabilities, Mapping) else None

        def hold(reason: str) -> None:
            decisions.append(
                FieldDecision(field_name, current, choice if isinstance(choice, str) else None,
                              False, confidence, reason, probabilities)
            )

        if not isinstance(choice, str):
            hold("answer has no choice string")
        elif confidence is None:
            hold("answer has no numeric confidence")
        elif choice == UNCHANGED:
            hold("model judged the instruction unrelated to this field")
        elif choice not in _ALLOWED[field_name]:
            # Guards against a drifting criteria map or a model that invents a
            # label; the schema's allowed set is the authority, not the answer.
            hold(f"choice {choice!r} is outside the allowed values")
        elif confidence < confidence_floor:
            hold(f"confidence {confidence:.2f} below floor {confidence_floor:.2f}")
        elif choice == current:
            hold("already at the requested value")
        else:
            updates[field_name] = choice
            decisions.append(FieldDecision(field_name, current, choice, True, confidence,
                                           "applied", probabilities))

    updated = replace(request, **updates) if updates else request
    updated.validate()
    return RoutingResult(
        request=updated,
        decisions=tuple(decisions),
        held=not updates,
        usage=payload.get("usage") if isinstance(payload.get("usage"), Mapping) else None,
    )


def route_instruction(
    instruction: str,
    request: GenerationRequest,
    *,
    call: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR,
    fields: tuple[str, ...] = ("density", "energy", "section"),
) -> RoutingResult:
    """Route one instruction. ``call`` performs the HTTP request.

    Any transport failure holds every knob rather than propagating: a garbled
    instruction must not be able to stop a session.
    """
    payload = build_request_payload(instruction, request, fields=fields)
    try:
        response = call(payload)
    except Exception as exc:  # noqa: BLE001 - reported, never raised at the caller
        return RoutingResult(request, (), held=True, error=f"{type(exc).__name__}: {exc}")
    if not isinstance(response, Mapping):
        return RoutingResult(request, (), held=True, error="call returned a non-mapping")
    return interpret_response(response, request, confidence_floor=confidence_floor)
