# 왼손 연주 → 오른손 솔로 실시간 실행기 사용법

이슈 #1852. `scripts/live_solo.py play`. 연구용이며 품질 승인 전(`quality_claimed: false`).

## 실행

```
bash /Users/ohhalim/git_box/two_hand/play.sh        # MIDI 건반 연결 시
bash /Users/ohhalim/git_box/two_hand/play.sh fl     # 건반 없이 FL Studio 자판 사용
```

| 방식 | 입력 | 출력 | FL Studio 설정 |
|---|---|---|---|
| 기본 | IAC가 아닌 유일한 MIDI 건반 | IAC `AI In` | Input에서 `AI In` 활성화, 솔로 채널에 같은 포트 번호 |
| `fl` | IAC `AI In`(FL의 MIDI Out 채널, Port 5) | IAC 버스 2(Serum #2, Port 7) | `docs/phase1/TYPING_KEYBOARD_FL.md`의 저장된 프로젝트 그대로 |

- `준비 완료` 문구 뒤 연주. 끝내기 Ctrl+C, 기본 30분
- 왼손 음역(가운데 도 아래) 권장. 들어온 모든 음을 왼손으로 취급
- 실행 전 저전력 모드 해제, 학습·채점 종료 권장. 실행 중이면 경고 문구 표시
- 사용 모델은 `/Users/ohhalim/git_box/two_hand/best.txt`에 적힌 파일

## 왼손 소리 지연 (HOLD)

온도 문자열의 아홉째 값(ms). 두 손을 같은 만큼 늦게 울려 오른손 계산 시간 확보. 0이면 기존 동작 그대로.

`play.sh`는 온도 문자열을 넘기지 않아 `live_solo.py`의 기본값 사용(현재 HOLD 0). 직접 지정하는 명령(30 ms):

```
O=/Users/ohhalim/git_box; cd $O/wt_rc_1780
$O/t3_aria/.venv/bin/python -u -W ignore scripts/live_solo.py play $O/t3_aria/aria "$(cat $O/two_hand/best.txt)" auto auto 8 30 0.9/0.6/0/70/0/0/0/60/30
```

FL Studio 자판이면 `auto auto` 대신 `"AI In" "버스 2"`.

### MIDI 건반

HOLD가 0보다 크면 가상 포트 `live solo left` 생성. 받은 왼손 음과 서스테인 페달(CC 64)을 HOLD ms 뒤 같은 순서로 전달.

1. `준비 완료` 문구 확인. 포트는 실행 중에만 존재
2. FL Studio Options → MIDI settings의 Input에서 `live solo left` 활성화, 솔로와 다른 포트 번호 지정
3. 같은 목록에서 건반은 비활성화. 켜 두면 왼손이 바로 한 번, HOLD ms 뒤 한 번 울림
4. 왼손 악기의 MIDI 입력 포트를 2의 번호로 지정(Serum #2의 입력 포트 7과 같은 방식)

- 미확인: 재실행 뒤 FL Studio가 포트 설정을 기억하는지, 목록에 없을 때 다시 찾는 메뉴 이름
- 선택된 채널이 다른 포트의 음도 함께 받는 동작 관측됨(`docs/phase1/TYPING_KEYBOARD_FL.md`). 왼손 악기 채널 선택 상태에서 솔로가 겹쳐 울리는지 미확인

### FL Studio 자판 (`fl`)

왼손이 이미 FL Studio 안에서 울리므로 FL Studio 안에서 HOLD ms만큼 지연. 이때 `live solo left`는 Input에서 켜지 않음.

- 방법 후보: 왼손 악기의 믹서 트랙에 원음 없이 지연음만 내는 지연 효과(반복 0회, HOLD ms) 삽입. 사용할 효과 이름, 조절 항목, ms 단위 지정 가능 여부 미확인
- 다른 후보: FL Studio 안의 왼손 소리를 끄고 왼손 악기가 `live solo left`를 받도록 설정. MIDI Out 채널로 되돌아온 음은 30 ms 안이면 제거. FL Studio의 실제 되돌림 시간 미확인, 30 ms를 넘으면 같은 음이 HOLD 간격으로 계속 반복될 위험
- 두 방법 동시 사용 금지(지연 두 배)

## 취향 반영

- 마음에 드는 솔로 직후 Enter. 직전 12초를 학습 구간으로 저장
- 표시한 구간을 학습 자료로 변환: `live_solo.py liked /Users/ohhalim/git_box/live_solo_sessions <출력 json>`
- 변환한 자료로 `two_hand.py train` 추가 학습

## 확인 상태

- 단위 시험 통과: 되돌아온 AI 음 제거(30 ms), 표시 구간 변환, 포트 선택
- 왼손 지연 출력: 대역 모델과 가상 포트로 확인(HOLD 30, 60, 90 ms). 순서 유지, 누락 0, 종료 뒤 남는 음 0. HOLD 대비 추가 지연 9회 중앙값 0.3~1.5 ms, 최대 1~62 ms(다른 작업의 부하가 큰 상태)
- 미확인: 실제 건반, FL Studio 경로, 학습이 없는 상태의 정식 지연, 실제 모델 실행 중 왼손 지연 편차
