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

## 취향 반영

- 마음에 드는 솔로 직후 Enter. 직전 12초를 학습 구간으로 저장
- 표시한 구간을 학습 자료로 변환: `live_solo.py liked /Users/ohhalim/git_box/live_solo_sessions <출력 json>`
- 변환한 자료로 `two_hand.py train` 추가 학습

## 확인 상태

- 단위 시험 통과: 되돌아온 AI 음 제거(30 ms), 표시 구간 변환, 포트 선택
- 미확인: 실제 건반, FL Studio 경로, 학습이 없는 상태의 정식 지연
