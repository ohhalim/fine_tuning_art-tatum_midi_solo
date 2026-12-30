#!/bin/bash
# 스튜디오 화면을 엶: 세럼, 코드 건반, 개인화를 한 화면에서. FL Studio 불필요. 설명: docs/STUDIO.md
# 이 창을 닫거나 Ctrl+C를 누르면 화면의 프로그램도 끝남
O=/Users/ohhalim/git_box/two_hand; C=${CODE_DIR:-/Users/ohhalim/git_box/wt_play}; PY=/Users/ohhalim/git_box/t3_aria/.venv/bin/python; B=$O/studio/bin/host; U=http://127.0.0.1:8377
if curl -s -o /dev/null -m 2 $U/; then echo "이미 켜져 있습니다."; [ -n "$STUDIO_QUIET" ] || open $U; exit 0; fi
mkdir -p $O/studio/bin; N=$(shasum -a 256 < $C/scripts/studio/host.swift)
if [ ! -x $B ] || [ "$N" != "$(cat $B.sum 2>/dev/null)" ]; then                   # 소리 프로그램의 코드가 바뀌었을 때만 다시 만듦
  echo "소리 프로그램을 만드는 중입니다(처음 한 번, 1분 안쪽)."
  swiftc -O -suppress-warnings $C/scripts/studio/host.swift -o $B.new || { echo "만들지 못했습니다. 개발 도구가 필요합니다: xcode-select --install"; exit 1; }
  mv $B.new $B; echo "$N" > $B.sum
fi
[ -s $O/studio/artists.json ] || $PY -W ignore $C/scripts/studio/train.py index $O/studio/artists.json
[ -n "$STUDIO_QUIET" ] || (for i in 1 2 3 4 5 6 7 8 9 10; do sleep .5; curl -s -o /dev/null -m 1 $U/ && { open $U; break; }; done) &
cd $C && exec env CODE_DIR=$C $PY -u -W ignore scripts/studio/server.py
