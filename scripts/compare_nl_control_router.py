#!/usr/bin/env python3
"""Compare the keyword baseline with the Jev router on synthetic instructions.

Without --live this makes no network call and prints the baseline only, plus
the exact payload the router would send. The model column is left blank rather
than filled with a guess: a mocked answer is not a measurement.

    python scripts/compare_nl_control_router.py
    python scripts/compare_nl_control_router.py --show-payload
    TYPESAFE_API_KEY=... python scripts/compare_nl_control_router.py --live   # billed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.app.schemas import GenerationRequest
from inference.control.nl_router import API_KEY_ENV, build_request_payload, route_instruction
from inference.control.rule_baseline import route_with_rules

# (instruction, (density, energy), expected changes; {} means "must hold")
CASES: list[tuple[str, tuple[str, str], dict[str, str]]] = [
    ("더 성기게", ("medium", "mid"), {"density": "sparse"}),
    ("좀 더 빽빽하게", ("medium", "mid"), {"density": "dense"}),
    ("조용히", ("medium", "mid"), {"energy": "low"}),
    ("더 강하게", ("medium", "mid"), {"energy": "high"}),
    ("play it sparser", ("medium", "mid"), {"density": "sparse"}),
    ("louder please", ("medium", "mid"), {"energy": "high"}),
    ("더 성기고 조용하게", ("medium", "mid"), {"density": "sparse", "energy": "low"}),
    ("조금만 더 채워", ("sparse", "mid"), {"density": "medium"}),
    ("여기서 더 세게", ("medium", "high"), {}),
    # No direction keyword: the baseline cannot reach these.
    ("숨 쉴 틈을 좀 줘", ("dense", "mid"), {"density": "medium"}),
    ("여백을 더 살려", ("medium", "mid"), {"density": "sparse"}),
    ("좀 밀어붙여", ("medium", "mid"), {"energy": "high"}),
    ("한 발 물러서서", ("medium", "high"), {"energy": "mid"}),
    ("너무 정신없어", ("dense", "mid"), {"density": "medium"}),
    ("힘을 좀 빼고", ("medium", "high"), {"energy": "mid"}),
    # Must hold.
    ("조용하지만 강하게", ("medium", "mid"), {}),
    ("좀 더 타툼처럼 쳐봐", ("medium", "mid"), {}),
    ("아까 그거 다시", ("medium", "mid"), {}),
    ("BPM 좀 올려", ("medium", "mid"), {}),
]

FIELDS = ("density", "energy")


def make_request(density: str, energy: str) -> GenerationRequest:
    request = GenerationRequest(bpm=128, chord_progression=["Dm7"], bars=2,
                                density=density, energy=energy)
    request.validate()
    return request


def changes(before: GenerationRequest, after: GenerationRequest) -> dict[str, str]:
    return {f: getattr(after, f) for f in FIELDS if getattr(after, f) != getattr(before, f)}


def live_caller():
    """Real HTTP call. Only reachable behind --live, and it is billed."""
    import urllib.request

    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise SystemExit(f"--live needs {API_KEY_ENV} in the environment")

    def call(payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            "https://api.typesafe.ai/v1/systemone", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read())

    return call


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="call the real API (billed; requires an API key)")
    parser.add_argument("--show-payload", action="store_true")
    args = parser.parse_args(argv)

    call = live_caller() if args.live else None

    if args.show_payload:
        print(json.dumps(build_request_payload("숨 쉴 틈을 좀 줘", make_request("dense", "mid"),
                                               fields=FIELDS), ensure_ascii=False, indent=2))
        print()

    width = max(len(c[0]) for c in CASES)
    header = f"{'instruction':<{width}}  {'now':<13} {'expected':<26} {'rules':<26}"
    if call:
        header += f" {'jev':<26}"
    print(header)

    tally = {"rules": [0, 0, 0], "jev": [0, 0, 0]}  # correct, wrong, missed
    for text, (density, energy), expected in CASES:
        request = make_request(density, energy)
        results = {"rules": changes(request, route_with_rules(text, request).request)}
        if call:
            routed = route_instruction(text, request, call=call, fields=FIELDS)
            results["jev"] = changes(request, routed.request)

        for name, got in results.items():
            correct, wrong, missed = tally[name]
            if got == expected:
                tally[name] = [correct + 1, wrong, missed]
            elif not got:
                tally[name] = [correct, wrong, missed + 1]
            else:
                tally[name] = [correct, wrong + 1, missed]

        row = (f"{text:<{width}}  {density + '/' + energy:<13} "
               f"{str(expected or 'hold'):<26} {str(results['rules'] or 'hold'):<26}")
        if call:
            row += f" {str(results['jev'] or 'hold'):<26}"
        print(row)

    print()
    total = len(CASES)
    for name in ("rules",) + (("jev",) if call else ()):
        correct, wrong, missed = tally[name]
        print(f"{name:<6} correct {correct}/{total} ({correct / total * 100:.0f}%)  "
              f"wrong {wrong}  held-when-it-should-act {missed}")
    if not call:
        print("\njev column omitted: no live call was made. A mocked answer is not a measurement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
