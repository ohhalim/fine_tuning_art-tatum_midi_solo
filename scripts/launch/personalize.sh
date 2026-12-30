#!/bin/bash
# 연주 중 Enter로 표시한 구간과 직접 친 녹음을 학습해 조건을 모두 통과한 경우에만 best.txt 교체. 설명: docs/PERSONALIZE.md
# 사용: personalize.sh [record <폴더> [both] [sound] [fl | 건반 이름의 일부] | read <폴더> | whose | undo | trial [own] | dry]   (없음: 개인화, record: 왼손과 오른손을 차례로 녹음, read: 녹음한 MIDI 점검과 저장, whose: 모델을 바꾸지 않고 읽어 둔 녹음으로 나를 배우는지만 확인(약 35분), undo: 직전 모델로, trial: 가상 연주자로 전 과정, trial own: 피아니스트의 곡을 녹음으로 삼아 전 과정, dry: 모델 없이 흐름만)
# 코드는 play.sh와 같은 폴더. 다른 폴더의 코드를 쓰면 온도 문자열(temp.txt)을 읽지 못하거나 일부 값이 무시될 수 있음
# 사용 중인 모델의 학습 기록에 자료 이름이 없고 자료가 data.json도 아니면 DATA=<이름>
PY=/Users/ohhalim/git_box/t3_aria/.venv/bin/python; CODE=${CODE_DIR:-/Users/ohhalim/git_box/wt_play}
if [ "$1" = record ]; then
  shift; exec $PY -u -W ignore $CODE/scripts/record_takes.py "$@"
fi
if [ "$1" = read ]; then
  shift; [ $# -gt 0 ] || { echo "사용: personalize.sh read <녹음 폴더 또는 .mid 파일들>"; exit 1; }
  exec $PY -W ignore $CODE/scripts/own_playing.py read "$@" ${OWN:-/Users/ohhalim/git_box/two_hand/own/own.json}
fi
if [ "$1" = whose ]; then
  cd $CODE && exec $PY -u -W ignore scripts/whose.py run
fi
if [ "$1" != undo ] && [ "$1" != dry ]; then
  if pmset -g batt | grep -q "Battery Power"; then echo "주의: 배터리 사용 중입니다. 전체 과정에 1시간 30분쯤 걸립니다."; fi
  if pmset -g | grep -qE "^ *(lowpowermode|powermode) +1"; then echo "주의: 저전력 모드입니다. 실제 시간 채점이 나쁘게 나오므로 끄고 다시 실행하세요."; fi
fi
cd $CODE && exec $PY -u -W ignore scripts/personalize.py "$@"
