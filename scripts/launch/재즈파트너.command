#!/bin/bash
# 두 번 클릭해서 여는 메뉴. 실제 일은 play.sh와 personalize.sh가 함
O=/Users/ohhalim/git_box/two_hand; R=/Users/ohhalim/git_box/recordings; C=${CODE_DIR:-/Users/ohhalim/git_box/wt_play}
do_() { if [ -n "$DRY" ]; then echo "실행: $*"; else "$@"; fi; }
# FL Studio를 쓰는 항목에서 켤 때마다 볼 것. 틀리면 경고 없이 소리만 없음
KEYS='FL Studio 확인(준비 완료 뒤): Options → MIDI settings의 Input에서 "live solo left" Port 8, "버스 2" Port 7이 켜졌는지, 채널 랙에서 빈 채널을 골랐는지'
FL='FL Studio 확인: 자판 아이콘이 켜졌는지(Cmd+T), Input의 "버스 2" Port 7이 켜졌는지, 채널 랙에서 빈 채널을 골랐는지, 칠 때 FL Studio 창이 앞에 있는지'
while :; do
  n=$(/Users/ohhalim/git_box/t3_aria/.venv/bin/python $C/scripts/own_playing.py count "$R" 2>/dev/null || echo 0)      # 두 손이 모두 있는 녹음의 수
  t=; cmp -s $O/new.txt $O/best.txt || [ ! $O/new.txt -nt $O/best.txt ] || t=" 9. 시험 모델로 바로 연주 (판정 전이거나 기준에 못 미친 모델)$(printf '\nx')"; t=${t%x}
  printf '\n=== 재즈 파트너 ===\n s. 스튜디오 화면 열기 (웹에서 세럼, 코드 건반, 개인화)\n 1. 바로 연주 (건반, 이 맥에서 소리)\n 2. 바로 연주 (맥 자판, 이 맥에서 소리)\n 3. FL Studio 소리로 연주 (건반)\n 4. FL Studio 소리로 연주 (FL Studio 자판)\n 5. 내 연주 녹음 (건반, 왼손 다음 오른손, 이 맥에서 소리)\n 6. 내 연주 녹음 (FL Studio 자판)\n 7. 내 녹음으로 개인화 (두 손 녹음 %s개, 1시간 30분쯤)\n 8. 직전 모델로 되돌리기\n%s 0. 끝내기\n번호를 누르고 Enter: ' "$n" "$t"
  read -r x || exit 0
  case "$x" in
    1) do_ bash $O/play.sh sound;; 2) do_ bash $O/play.sh sound keys;; 3) echo "$KEYS"; do_ bash $O/play.sh;; 4) echo "$FL"; do_ bash $O/play.sh fl;;
    5) mkdir -p "$R"; do_ bash $O/personalize.sh record "$R" sound;; 6) echo "$FL"; mkdir -p "$R"; do_ bash $O/personalize.sh record "$R" fl;;
    7) if [ "$n" = 0 ] && ! ls /Users/ohhalim/git_box/live_solo_sessions/*.json >/dev/null 2>&1; then echo "아직 두 손이 모두 있는 녹음이 없습니다. 5번으로 먼저 녹음하세요(서로 다른 왼손 3개 이상, 모두 합쳐 30분쯤)."; else [ "$n" = 0 ] || do_ bash $O/personalize.sh read "$R" && do_ bash $O/personalize.sh; fi;;
    s|S|ㄴ) echo "브라우저에 화면이 열립니다. 끝낼 때는 이 창에서 Ctrl+C."; do_ bash $O/studio.sh;;
    8) do_ bash $O/personalize.sh undo;; 9) do_ bash $O/play.sh new sound;; 0|q) exit 0;; *) echo "s나 0~9 가운데 하나를 누르세요.";;
  esac
done
