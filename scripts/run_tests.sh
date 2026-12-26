#!/bin/bash
# 시험 파일마다 프로세스 하나씩, 동시에 여러 개 실행. GPU와 비공개 자료 불필요. CI와 로컬이 같은 명령 사용
# 사용: scripts/run_tests.sh [시험 이름...]   예: scripts/run_tests.sh two_hand live_solo   (없음: 전체)
# 환경 변수: PYTHON(기본 python3), JOBS(기본 4), LIMIT(파일당 제한 시간 초, 기본 240), SKIP(뺄 시험 이름, 공백 구분)
cd "$(dirname "$0")/.." || exit 1
export PYTHON=${PYTHON:-python3} LIMIT=${LIMIT:-240} OMP_NUM_THREADS=1
if [ "$1" = --one ]; then
  f=$2; name=$(basename "$f" .py)
  # unittest 클래스 없이 assert 함수만 있는 시험은 파일을 직접 실행
  if grep -q "TestCase" "$f"; then set -- -m unittest "tests.$name"; else set -- "$f"; fi
  out=$(perl -e 'alarm shift; exec @ARGV' "$LIMIT" "$PYTHON" -W ignore "$@" 2>&1); code=$?
  sum=$(grep -E '^(Ran|OK|FAILED)' <<< "$out" | tr '\n' ' ')
  if [ $code = 0 ]; then echo "통과 $name ${sum}"; else printf '실패 %s (종료 코드 %s)\n%s\n' "$name" "$code" "$out"; fi
  exit $((code != 0))
fi
if [ $# -gt 0 ]; then files=(); for n in "$@"; do files+=("tests/test_${n#test_}.py"); done; else
  files=()
  for f in tests/test_*.py; do
    n=$(basename "$f" .py)
    case " ${SKIP:-} " in *" ${n#test_} "*) echo "제외 $n";; *) files+=("$f");; esac
  done
fi
for f in "${files[@]}"; do [ -f "$f" ] || { echo "시험 파일 없음: $f"; exit 1; }; done
printf '%s\n' "${files[@]}" | xargs -P "${JOBS:-4}" -n 1 bash scripts/run_tests.sh --one
code=$?
[ $code = 0 ] && echo "전체 ${#files[@]}개 파일 통과" || echo "실패한 시험 있음"
exit $((code != 0))
