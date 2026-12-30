#!/bin/bash
# 사용: play.sh [new] [sound] [fl | 건반 이름의 일부 | keys] [분]        설명: docs/LIVE_SOLO.md
#   sound: 두 손의 소리를 이 맥에서 바로 냄(fluidsynth). FL Studio 불필요. 예: play.sh sound, play.sh sound "USB MIDI"
#   sound keys: 건반 없이 맥 자판으로. 자판 창이 열림
#   없음:  연결된 MIDI 건반 -> 오른손 솔로 -> IAC 버스 2. 건반이 여럿이면 번호로 고름
#   fl:    FL Studio 자판(MIDI Out 채널, IAC AI In) -> 오른손 솔로 -> IAC 버스 2
#   이름:  그 이름의 건반. 예: play.sh "USB MIDI" 60
#   web:   스튜디오 화면(studio.sh)이 쓰는 말. 소리와 건반은 그 화면이 맡음. MODEL에 가중치 경로를 넣으면 그 모델로 연주
#   BPM=126을 앞에 넣으면 그 빠르기의 곡 박자에 맞춤(맨 왼쪽 건반을 박에 맞춰 네 번). PACE는 솔로가 촘촘한 정도(1.6)
#   SPLIT=72를 앞에 넣으면 그 음(C5)부터 위는 내 솔로. 치는 동안 AI는 쉬고, 멈추면 이어받음
#   new:   시험 중인 새 모델(최종 판정 전). 다른 말과 함께 쓸 수 있음. 예: play.sh new fl
A=/Users/ohhalim/git_box/t3_aria; O=/Users/ohhalim/git_box/two_hand; W=${MODEL:-$(cat $O/best.txt)}; I=auto; S="버스 2"; T=30
for x in "$@"; do case "$x" in new) W=$(cat $O/new.txt) || exit 1;; sound) S=sound;; web) I="web keys"; S=virtual;; fl) I="AI In";; *[!0-9.]*) I="$x";; ?*) T="$x";; esac; done
. $O/gpu.sh; P=$(gpu_pid "$GPU_LOCK")
# 자동 시험이 GPU를 쓰는 중이면 연주하는 동안 멈춰 둠(SIGSTOP). 연주가 끝나면 아래 보조 프로세스가 이어 줌. 이미 멈춰 있던 것은 건드리지 않음
tree() { local c; echo $1; for c in $(pgrep -P $1); do tree $c; done; }
K=; trap 'kill -CONT $K 2>/dev/null; exit 130' INT TERM HUP                 # 아래 보조 프로세스가 지키기 전에 멈추라는 신호가 와도 시험을 이어 줌
if [ -n "$P" ] && kill -0 "$P" 2>/dev/null && ! grep -q "^pid $P play " "$GPU_LOCK/owner"; then      # 다른 창의 연주는 멈추지 않음(두 번째 실행은 프로그램이 거절)
  for x in 1 2; do for p in $(tree $P); do case "$(ps -o stat= -p $p)" in ""|T*) ;; *) K="$K $p"; kill -STOP $p 2>/dev/null;; esac; done; done      # 두 번: 그사이 새로 생긴 자식까지
  [ -n "$K" ] && { echo "돌고 있던 시험을 멈췄습니다. 연주가 끝나면 이어집니다: $(cat "$GPU_LOCK/owner" 2>/dev/null)"; echo "$(date '+%m-%d %H:%M:%S') 연주로 멈춤 $(cat "$GPU_LOCK/owner")" >> ${PAUSED_LOG:-$O/paused.log}; }
fi
if pmset -g | grep -qE "^ *(lowpowermode|powermode) +1"; then echo "주의: 저전력 모드입니다. 끄면 반응이 빨라집니다."; fi
if [ "$S" = sound ] && osascript -e 'get volume settings' 2>/dev/null | grep -qE "output volume:0,|output muted:true"; then echo "주의: 맥이 음소거이거나 소리 크기가 0입니다. 키보드의 소리 키우기 키를 누르세요."; fi
echo "모델: ${W#$O/}"
# 연주하는 동안 GPU 잠금 보유: 자동 실험이 도중에 시작하지 않음. 뒤에서 잡으므로 다른 작업이 잠갔어도 연주는 기다리지 않음
# 주인 $$는 아래 exec 뒤 연주 프로그램의 번호. 그 프로그램이 어떻게 끝나도 1초 안에 해제
(
  over() { [ -n "$K" ] && kill -CONT $K 2>/dev/null && echo "$(date '+%m-%d %H:%M:%S') 다시 이음" >> ${PAUSED_LOG:-$O/paused.log}; exit; }
  sleep() { kill -0 $$ 2>/dev/null || over; command sleep 1; }         # gpu_lock도 이것으로 기다림
  trap '' INT TERM HUP TSTP; gpu_lock play; trap '' INT TERM HUP
  while :; do sleep; done
) </dev/null >/dev/null 2>&1 &
trap - INT TERM HUP
X=(); [ -n "$SPLIT" ] && X=("" "$BPM" "${PACE:-1.6}" "$SPLIT"); [ -z "$SPLIT" ] && [ -n "$BPM" ] && X=("" "$BPM" "${PACE:-1.6}")
cd ${CODE_DIR:-/Users/ohhalim/git_box/wt_play} && exec $A/.venv/bin/python -u -W ignore scripts/live_solo.py play $A/aria "$W" "$I" "$S" 8 "$T" "${X[@]}"
