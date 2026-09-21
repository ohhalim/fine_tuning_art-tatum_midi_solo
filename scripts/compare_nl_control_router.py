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


def _read_key() -> str:
    """Read the key without it ever reaching argv, output, or a log line.

    A file path is safer than passing the secret itself: ``TYPESAFE_API_KEY``
    still works, but a path in ``TYPESAFE_API_KEY_FILE`` keeps the value out of
    the environment block that any child process can read.
    """
    path = os.environ.get(f"{API_KEY_ENV}_FILE")
    if path:
        return Path(path).read_text(encoding="utf-8").strip()
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise SystemExit(f"--live needs {API_KEY_ENV} or {API_KEY_ENV}_FILE")
    return key.strip()


def live_caller(stats: list[dict]):
    """Real HTTP call. Only reachable behind --live, and it is billed.

    Every error message is scrubbed of the key before it leaves this function:
    servers echo request material, and an exception string is the easiest way
    for a secret to end up in a log.
    """
    import time
    import urllib.error
    import urllib.request

    key = _read_key()

    def scrub(text: str) -> str:
        return text.replace(key, "<redacted>") if key else text

    def call(payload):
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            "https://api.typesafe.ai/v1/systemone", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                parsed = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = scrub(exc.read().decode("utf-8", "replace")[:400])
            # 401/402/429 are not worth retrying; surface the status and stop.
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
        except Exception as exc:
            raise RuntimeError(scrub(f"{type(exc).__name__}: {exc}")) from None
        stats.append({
            "latency_ms": (time.perf_counter() - started) * 1000,
            "usage": parsed.get("usage"),
            "model": parsed.get("model"),
        })
        return parsed

    return call


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="call the real API (billed; requires an API key)")
    parser.add_argument("--show-payload", action="store_true")
    parser.add_argument("--only", help="comma-separated instruction substrings to run")
    parser.add_argument("--limit", type=int, help="hard cap on live calls")
    args = parser.parse_args(argv)

    cases = CASES
    if args.only:
        wanted = [w.strip() for w in args.only.split(",") if w.strip()]
        cases = [c for c in CASES if any(w in c[0] for w in wanted)]
    if args.limit is not None:
        cases = cases[: args.limit]

    stats: list[dict] = []
    call = live_caller(stats) if args.live else None

    if args.show_payload:
        print(json.dumps(build_request_payload("숨 쉴 틈을 좀 줘", make_request("dense", "mid"),
                                               fields=FIELDS), ensure_ascii=False, indent=2))
        print()

    width = max(len(c[0]) for c in cases)
    header = f"{'instruction':<{width}}  {'now':<13} {'expected':<26} {'rules':<26}"
    if call:
        header += f" {'jev':<26}"
    print(header)

    tally = {"rules": [0, 0, 0], "jev": [0, 0, 0]}  # correct, wrong, missed
    for text, (density, energy), expected in cases:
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
    total = len(cases)
    for name in ("rules",) + (("jev",) if call else ()):
        correct, wrong, missed = tally[name]
        print(f"{name:<6} correct {correct}/{total} ({correct / total * 100:.0f}%)  "
              f"wrong {wrong}  held-when-it-should-act {missed}")
    if not call:
        print("\njev column omitted: no live call was made. A mocked answer is not a measurement.")
    elif stats:
        latencies = sorted(s["latency_ms"] for s in stats)
        tokens = sum((s["usage"] or {}).get("input_tokens") or 0 for s in stats)
        print(f"\ncalls {len(stats)}  model {stats[0]['model']}  "
              f"latency p50 {latencies[len(latencies) // 2]:.0f}ms max {latencies[-1]:.0f}ms  "
              f"input_tokens {tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
