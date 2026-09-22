from __future__ import annotations

import unittest

from inference.app.schemas import GenerationRequest
from inference.control.nl_router import (
    API_KEY_ENV,
    API_URL,
    DEFAULT_CONFIDENCE_FLOOR,
    UNCHANGED,
    build_request_payload,
    interpret_response,
    route_instruction,
)
from inference.control.rule_baseline import route_with_rules


def req(**kwargs) -> GenerationRequest:
    base = dict(bpm=128, chord_progression=["Dm7", "G7"], bars=2,
                section="drop", energy="mid", density="medium")
    base.update(kwargs)
    r = GenerationRequest(**base)
    r.validate()
    return r


def answer(choice, confidence, probabilities=None):
    return {"type": "choice", "choice": choice, "confidence": confidence,
            "probabilities": probabilities or {}}


class PayloadTests(unittest.TestCase):
    def test_payload_matches_the_documented_shape(self):
        payload = build_request_payload("더 성기게", req())

        self.assertEqual("jev-latest", payload["model"])
        self.assertEqual("더 성기게", payload["state"]["instruction"])
        # Relative instructions need the current value to resolve against.
        self.assertEqual({"density": "medium", "energy": "mid", "section": "drop"},
                         payload["state"]["current_settings"])
        self.assertEqual({"density", "energy", "section"}, set(payload["questions"]))
        self.assertTrue(all(q["type"] == "choice" for q in payload["questions"].values()))

    def test_every_question_offers_an_explicit_no_op(self):
        """Without it the model must pick a knob change for every field."""
        payload = build_request_payload("조용히", req())

        for name, question in payload["questions"].items():
            self.assertIn(UNCHANGED, question["criteria"], name)

    def test_criteria_cover_exactly_the_schema_values(self):
        payload = build_request_payload("조용히", req())

        self.assertEqual({"sparse", "medium", "dense", UNCHANGED},
                         set(payload["questions"]["density"]["criteria"]))
        self.assertEqual({"low", "mid", "high", UNCHANGED},
                         set(payload["questions"]["energy"]["criteria"]))

    def test_no_performance_data_is_sent(self):
        """Only the instruction and three labels leave the machine."""
        payload = build_request_payload("더 세게", req(chord_progression=["Cmaj7"], seed=7))
        flat = repr(payload)

        self.assertNotIn("Cmaj7", flat)
        self.assertNotIn("seed", flat)

    def test_blank_instruction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be blank"):
            build_request_payload("   ", req())


class InterpretTests(unittest.TestCase):
    def test_confident_answer_is_applied(self):
        result = interpret_response(
            {"answers": {"density": answer("sparse", 0.94), "energy": answer(UNCHANGED, 0.9)}},
            req(),
        )

        self.assertEqual("sparse", result.request.density)
        self.assertEqual("mid", result.request.energy)
        self.assertEqual(("density",), result.changed_fields)
        self.assertFalse(result.held)

    def test_low_confidence_holds(self):
        low = DEFAULT_CONFIDENCE_FLOOR - 0.01
        result = interpret_response({"answers": {"density": answer("dense", low)}}, req())

        self.assertEqual("medium", result.request.density)
        self.assertTrue(result.held)
        self.assertIn("below floor", result.decisions[0].reason)

    def test_ambiguous_answer_holds(self):
        """Spread probability is exactly what the model reports as unsure."""
        result = interpret_response(
            {"answers": {"density": answer("dense", 0.21, {"sparse": 0.34, "medium": 0.33,
                                                           "dense": 0.33})}},
            req(),
        )

        self.assertTrue(result.held)
        self.assertEqual("medium", result.request.density)

    def test_label_outside_the_schema_holds(self):
        result = interpret_response({"answers": {"density": answer("very_dense", 0.99)}}, req())

        self.assertTrue(result.held)
        self.assertIn("outside the allowed values", result.decisions[0].reason)

    def test_value_already_current_is_not_a_change(self):
        result = interpret_response({"answers": {"energy": answer("mid", 0.99)}}, req())

        self.assertTrue(result.held)
        self.assertIn("already at", result.decisions[0].reason)

    def test_malformed_answers_hold_rather_than_raise(self):
        for payload in ({}, {"answers": []}, {"answers": {"density": "sparse"}},
                        {"answers": {"density": {"choice": "sparse"}}},
                        {"answers": {"density": answer(None, 0.9)}},
                        {"answers": {"density": answer("sparse", True)}}):
            with self.subTest(payload=payload):
                result = interpret_response(payload, req())
                self.assertTrue(result.held)
                self.assertEqual("medium", result.request.density)

    def test_result_request_always_validates(self):
        result = interpret_response(
            {"answers": {"density": answer("dense", 0.99), "energy": answer("high", 0.99),
                         "section": answer("build", 0.99)}},
            req(),
        )
        result.request.validate()

        self.assertEqual(("dense", "high", "build"),
                         (result.request.density, result.request.energy, result.request.section))


class TransportTests(unittest.TestCase):
    def test_api_error_holds_everything(self):
        def boom(_payload):
            raise ConnectionError("api down")

        result = route_instruction("더 성기게", req(), call=boom)

        self.assertTrue(result.held)
        self.assertEqual("medium", result.request.density)
        self.assertIn("api down", result.error)

    def test_non_mapping_response_holds(self):
        result = route_instruction("더 성기게", req(), call=lambda _p: "oops")

        self.assertTrue(result.held)
        self.assertIn("non-mapping", result.error)

    def test_round_trip_through_a_stub_call(self):
        seen = {}

        def stub(payload):
            seen.update(payload)
            return {"answers": {"energy": answer("high", 0.97)},
                    "usage": {"input_tokens": 120, "output_tokens": 0}}

        result = route_instruction("좀 더 강하게", req(), call=stub)

        self.assertEqual("high", result.request.energy)
        self.assertEqual("좀 더 강하게", seen["state"]["instruction"])
        self.assertEqual(120, result.usage["input_tokens"])


class RuleBaselineTests(unittest.TestCase):
    def test_korean_direction_words(self):
        self.assertEqual("sparse", route_with_rules("더 성기게", req()).request.density)
        self.assertEqual("low", route_with_rules("조금 조용히", req()).request.energy)
        self.assertEqual("high", route_with_rules("더 강하게", req()).request.energy)

    def test_relative_step_respects_the_current_value(self):
        self.assertEqual("medium", route_with_rules("더 빽빽하게", req(density="sparse")).request.density)
        self.assertEqual("dense", route_with_rules("더 빽빽하게", req(density="medium")).request.density)

    def test_scale_end_holds(self):
        result = route_with_rules("더 조용히", req(energy="low"))

        self.assertTrue(result.held)
        self.assertEqual("low", result.request.energy)

    def test_contradictory_instruction_holds(self):
        result = route_with_rules("조용하지만 강하게", req())

        self.assertEqual("mid", result.request.energy)

    def test_unknown_phrasing_holds(self):
        result = route_with_rules("좀 더 타툼처럼 쳐봐", req())

        self.assertTrue(result.held)


class ConstantsTests(unittest.TestCase):
    def test_documented_endpoint_and_env_var(self):
        self.assertEqual("https://api.typesafe.ai/v1/systemone", API_URL)
        self.assertEqual("TYPESAFE_API_KEY", API_KEY_ENV)


class FloorSweepTests(unittest.TestCase):
    """One paid run must be enough to score every floor we might pick."""

    def _raw(self):
        # Shapes match what --save-raw writes; values are synthetic, not Jev output.
        return [
            # Correct at any floor: confident and right.
            {"instruction": "더 성기게", "current": {"density": "medium", "energy": "mid"},
             "expected": {"density": "sparse"},
             "response": {"answers": {"density": answer("sparse", 0.95),
                                      "energy": answer(UNCHANGED, 0.9)}}},
            # Wrong but unsure: a higher floor should turn this into a hold.
            {"instruction": "너무 정신없어", "current": {"density": "dense", "energy": "mid"},
             "expected": {"density": "medium"},
             "response": {"answers": {"density": answer("sparse", 0.55),
                                      "energy": answer(UNCHANGED, 0.9)}}},
            # Wrong and confident: no floor can save this one.
            {"instruction": "조용하지만 강하게", "current": {"density": "medium", "energy": "mid"},
             "expected": {},
             "response": {"answers": {"density": answer(UNCHANGED, 0.9),
                                      "energy": answer("high", 0.97)}}},
        ]

    def test_raising_the_floor_converts_unsure_wrongs_into_holds(self):
        from scripts.compare_nl_control_router import score_at_floor

        raw = self._raw()
        self.assertEqual((1, 2, 0), score_at_floor(raw, 0.5))
        # Above 0.55 the unsure wrong answer is held instead of applied.
        self.assertEqual((1, 1, 1), score_at_floor(raw, 0.6))
        # Above 0.95 even the correct one is held; nothing is applied.
        self.assertEqual((1, 0, 2), score_at_floor(raw, 0.99))

    def test_replay_makes_no_network_call(self):
        import json
        import tempfile
        from pathlib import Path

        from scripts.compare_nl_control_router import replay

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.json"
            path.write_text(json.dumps(self._raw()), encoding="utf-8")
            # No `call` is involved anywhere in this path.
            self.assertEqual(0, replay(path, sweep=True, floor=None))
