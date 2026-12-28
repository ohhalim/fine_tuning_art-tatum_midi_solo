# 왼손 연주 → 오른손 솔로 실시간 실행기 사용법

이슈 #1852. `scripts/live_solo.py play`. 연구용이며 품질 승인 전(`quality_claimed: false`). 연주를 시작할 때 볼 문서는 이것 하나.

## 가장 쉬운 시작

FL Studio 없이 이 맥에서 바로 소리. 설정 없음. 세럼 소리로 치거나 소리를 고치고, 피아니스트를 골라 학습하려면 웹 화면(`docs/STUDIO.md`).

1. 맥의 음소거를 풀고 소리 크기를 올림. 이어폰은 켜기 전에 연결(블루투스는 소리가 늦음)
2. `~/git_box/two_hand/재즈파트너.command` 두 번 클릭
3. MIDI 건반이 있으면 `1`, 없으면 `2`(맥 자판)를 누르고 Enter
4. 짧은 확인음이 나고 `준비 완료`가 보이면 왼손을 침. 왼손은 일렉트릭 피아노, AI의 솔로는 피아노 소리
5. 마음에 들면 Enter, 끝내기는 Ctrl+C. 맥 자판으로 칠 때는 자판 창에서 Enter와 Esc

확인음이 들리지 않으면 "문제가 있을 때" 11번. FL Studio의 악기로 들으려면 아래 설정.

## FL Studio로 들을 때: 처음 한 번만 하는 설정

- FL Studio 메뉴 이름은 2026-12-25에 읽은 공식 온라인 매뉴얼 기준. 실제 화면으로는 미확인
- **확인 필요** 표시: 공식 자료에서 찾지 못했거나 이 컴퓨터에서 아직 해 보지 않은 것
- 왼손 소리 지연(HOLD) 30 ms 기준. 화면에 `왼손 소리 지연` 문구가 없으면 HOLD 0이며, 달라지는 단계는 "왼손 소리 지연 (HOLD)" 참조

공통 1~6번을 끝낸 뒤 MIDI 건반(A) 또는 FL Studio 자판(B) 가운데 하나.

### 공통

1. FL Studio 버전 확인. 2026.1.2에서 "재생을 멈춘 상태에서 MIDI Out이 음을 보내지 않는" 버그 수정(자판 방식에 해당). 2026.1이나 2026.1.1이면 업데이트. 2026.1.2 이상이면 그대로 사용. 더 예전 버전에도 있는지는 **확인 필요**. 2026.2.3에서는 MIDI 설정 창 충돌 2건 수정
2. 맥의 `오디오 MIDI 설정 → 윈도우 → MIDI 스튜디오 보기 → IAC 드라이버` 더블클릭, "기기가 온라인 상태임" 선택, 버스 두 개(`AI In`, `버스 2`) 확인 뒤 `적용`
3. `Options → Audio settings`의 `Buffer length`: Apple Silicon은 128 samples, 소리가 끊기면 192, 256 순서로 증가. Intel 맥은 10~20 ms
4. `Options` 메뉴의 `Enable MIDI remote control` 선택 확인. 이어서 `Options → MIDI settings`
   - Input: `버스 2` Enable, Port 7
   - Input의 `AI In`은 켜지 않음(FL Studio가 자기 출력을 다시 받아 반복될 위험)
   - `Link note on velocity to`: `Velocity`. `[none]`이면 모든 음이 세기 100으로 고정
   - 서스테인 페달을 쓰면 `Foot pedal controls note off` 해제. 선택돼 있으면 페달 신호가 악기에 전달되지 않음
5. 솔로 악기(Serum 등 VST/AU): 플러그인 창의 설정 아이콘(톱니바퀴) → `Settings` 탭 → MIDI 묶음 → `Input port` 7
   - FL Studio 자체 악기에는 이 설정이 없음. 이때는 채널 단추 오른쪽 클릭 → `Receive notes from` → 해당 포트
6. 소리 없는 빈 채널(샘플을 넣지 않은 Sampler) 하나 추가. 채널 랙 메뉴의 `Add one`. 연주할 때는 이 채널을 선택해 둠
   - 이유: FL Studio는 포트가 맞는 악기 외에 **선택된 채널에도** 같은 음을 보냄. 왼손 악기를 선택해 두면 솔로가 왼손 악기에서도 울림. 빈 채널을 선택하는 구성 전체는 아직 해 보지 않음(**확인 필요**)

### A. MIDI 건반

1. 건반을 연결하고 터미널에서 `bash ~/git_box/two_hand/play.sh`. `준비 완료`까지 대기. `live solo left` 포트는 실행 중에만 존재
2. `Options → MIDI settings`에서 `Refresh device list`. Input 목록에서
   - `live solo left`: Enable, Port 8
   - 건반 자체: Enable 해제
3. 왼손 악기(VST/AU): 솔로 악기와 같은 방법으로 `Input port` 8
4. 빈 채널을 선택하고 건반 연주. 왼손 소리와 솔로가 한 번씩 들리면 완료
5. FL Studio 프로젝트 저장. 다음부터 이 프로젝트 사용

### B. FL Studio 자판

1. `Options → MIDI settings`의 Output: `AI In` Port 5. `Send master sync`는 끔
2. MIDI Out 채널 추가, `Port` 5
3. MIDI Out 채널과 왼손 악기 채널에 각각: 채널 단추 오른쪽 클릭 → `Receive notes from` → 자판 항목. 메뉴 안의 자판 항목 이름은 **확인 필요**
   - 잠긴 채널은 자물쇠 표시와 주황색 선택등. 자판 하나를 두 채널이 함께 받는 구성
   - 자판 항목이 없으면 "문제가 있을 때" 5번의 Layer 방식
4. 도구 모음의 `Typing keyboard to Piano keyboard` 아이콘 켬(Cmd+T, 또는 `Options → Typing to piano keyboard`). 같은 아이콘 오른쪽 클릭 → `Octave`에서 낮은 옥타브 선택
   - FL Studio는 가운데 도를 C5로 표시. 왼손은 C5 아래 권장
5. 왼손 악기를 따로 쓰는 믹서 트랙으로 보냄. 채널 선택 뒤 Cmd+L(`Assign selected to free mixer track(s)`). 새 악기는 기본이 Master라 그대로 두면 다음 단계에서 솔로도 함께 늦어짐
6. 그 믹서 트랙의 지연 아이콘(`Track delay`) 왼쪽 클릭 → `Set in ms (milliseconds)`
   - 먼저 `500` 입력. 빈 채널을 선택하고 재생을 멈춘 채 자판을 쳐서 왼손 소리가 확실히 늦어지는지 확인
   - 늦어지면 `30`으로 변경. 아이콘이 파란색이면 직접 넣은 값이 있는 상태
   - 늦어지지 않으면 같은 메뉴의 `Bypass track latency compensation`을 `Never`로 바꾸고 다시 확인
7. 빈 채널을 선택한 상태로 `play.sh fl`을 실행하고 자판 연주. 왼손 소리, 터미널의 `왼손 입력을 받았습니다.`, 솔로를 차례로 확인
8. FL Studio 프로젝트 저장

## 매번 하는 것

| 순서 | MIDI 건반 | FL Studio 자판 |
|---|---|---|
| 1 | 저전력 모드 해제, GPU를 쓰는 작업 종료, 건반 연결 | 저전력 모드 해제, GPU를 쓰는 작업 종료 |
| 2 | `bash ~/git_box/two_hand/play.sh` | `bash ~/git_box/two_hand/play.sh fl` |
| 3 | `준비 완료`를 본 뒤 FL Studio 실행, 저장한 프로젝트 열기 | FL Studio에서 저장한 프로젝트 열기 |
| 4 | `Options → MIDI settings`의 Input에서 `live solo left`가 Enable, Port 8인지 확인 | 자판 아이콘 켜짐 확인 |
| 5 | 빈 채널 선택 | 빈 채널 선택, FL Studio 창을 앞에 둠 |
| 6 | 연주. 끝내기는 터미널에서 Ctrl+C | 연주. 끝내기는 터미널에서 Ctrl+C |

- MIDI 건반: FL Studio가 이미 열려 있으면 `준비 완료` 뒤 `Refresh device list`. 누르기 전에 프로젝트 저장
- MIDI 건반: 실행기를 다시 켤 때마다 4번 확인. FL Studio가 사라졌다 다시 생긴 포트의 Enable과 번호를 기억하는지는 **확인 필요**. 2026.1.6부터 새 기기가 연결되면 켤 수 있는 알림 표시

## 실행

```
bash ~/git_box/two_hand/play.sh sound         # 연결된 MIDI 건반, 소리는 이 맥에서 바로
bash ~/git_box/two_hand/play.sh sound keys    # 건반 없이 맥 자판, 소리는 이 맥에서 바로
bash ~/git_box/two_hand/play.sh               # 연결된 MIDI 건반, 소리는 FL Studio
bash ~/git_box/two_hand/play.sh "USB MIDI"    # 이름에 이 글자가 있는 건반
bash ~/git_box/two_hand/play.sh fl            # 건반 없이 FL Studio 자판
bash ~/git_box/two_hand/play.sh new fl        # 시험 중인 새 모델이 있을 때. 위의 어느 방식과도 함께 사용
```

끝에 숫자를 붙이면 연주 시간(분). 기본 30, 첫 음을 기다린 시간 포함.

| 방식 | 실행기 입력 | 실행기 출력 | 왼손 소리의 경로 |
|---|---|---|---|
| `sound` | 아래 두 방식과 같고, `sound keys`는 자판 창의 `live solo keys` | 없음. fluidsynth로 바로 | 실행기 → fluidsynth 채널 1(솔로는 채널 2) |
| MIDI 건반 | IAC, FL Studio, `Transport` 포트를 뺀 입력. 여럿이면 번호로 선택 | IAC `버스 2`(솔로), `live solo left`(왼손) | `live solo left` Port 8 → 왼손 악기 |
| `fl` | IAC `AI In` | IAC `버스 2`(솔로) | FL Studio 자판 → 왼손 악기 → 믹서 트랙 지연 |

- `fl`: FL Studio 창이 앞에 있을 때만 자판 입력
- `fl`: MIDI Out 채널은 음을 밖으로 보내는 채널이라 그 자체로는 소리 없음
- 왼손 음역(가운데 도 아래) 권장. 들어온 모든 음을 왼손으로 취급
- 연주하는 동안 GPU를 쉬지 않게 하는 보조 프로세스가 함께 실행되고, 연주가 끝나면 같이 종료. 반응이 빨라지는 대신 전력 사용 증가(`TWO_HAND_OVERFIT.md` 73절. 실제 시간 약 9분 동안 열 압력 0)
- 저전력 모드이면 `play.sh`가 경고 문구 표시
- 연주하는 동안 `play.sh`가 GPU 잠금 보유. 자동 실험은 연주가 끝난 뒤 시작. 이미 돌고 있던 실험은 연주하는 동안 멈추고, 연주가 끝나면 1초 안에 이어짐(`~/git_box/two_hand/paused.log`에 시각 기록)
- 왼손 쉼: 누른 건반도 페달로 이어지는 음도 없이 8초가 지나면 솔로가 0.4초 넘게 비는 첫 자리에서, 늦어도 10초에 멈춤. 모델은 소리 없이 계속 계획하므로 다시 친 뒤의 솔로는 이 기능이 없을 때와 같음(쉬는 동안 GPU 사용도 같음). 온도 문자열의 열넷째 값(ms), 없으면 8000, 0이면 멈추지 않음. 끄려면 값이 열셋인 `temp.txt` 끝에 `/0` 추가. 근거: 녹음 2,761곡에서 왼손이 쉬는 동안 솔로가 더 이어진 일은 3초 기준 한 시간에 4.8번, 8초 기준 0.8번. 느린 곡의 두 마디(분당 60박)까지 솔로 도중에 끊기지 않도록 8초
- 솔로의 세기: 모델이 아는 세기는 8단계(10 간격)라, 악기로 보낼 때 단계 안에서 고르게 흩고 폭을 1.15배로 넓힘. 음과 시각은 그대로. 연주 기록에는 모델의 원래 값 저장. 온도 문자열의 열다섯째 값, 없으면 1.15, 0이면 끔. 근거: 피아니스트 372곡과 비교해 세기만으로 구별되는 정도 1.000 → .742, 타건 세기의 표준편차 8.9 → 10.5(실제 10.5)
- 사용 모델은 `~/git_box/two_hand/best.txt`(`new`이면 `new.txt`)에 적힌 파일. 같은 폴더에 `temp.txt`가 있으면 그 온도 문자열로 연주하며, 모델을 바꾸거나 되돌리면 설정도 함께 바뀜

## 이 맥에서 바로 소리 (`sound`)

- fluidsynth 하나가 두 손을 채널을 나눠 연주. 음색 파일은 GeneralUser GS 1.471(`~/.local/share/soundfonts/generaluser-gs/v1.471.sf2`)
- 왼손 일렉트릭 피아노(GM 5번), 솔로 피아노(GM 1번). 이유: 어느 음이 AI의 것인지 들림. 같은 화음을 비교하면 솔로가 있는 1~4 kHz에서 왼손이 피아노일 때보다 20 dB 작아 솔로를 덜 가림
- 소리 크기: 맥의 소리 크기로 조절. 그래도 작거나 크면 `SOUND_GAIN=0.9 bash ~/git_box/two_hand/play.sh sound`(기본 0.7)
- 소리가 늦는 정도(맥 내장 스피커): 보낸 음이 fluidsynth에 닿기까지 중앙 0.1 ms·최대 2.5 ms, 소리 버퍼 128샘플(2.9 ms)과 그 차례를 기다리는 시간(최대 2.9 ms), 장치 3.2 ms. 모두 더해 보통 8 ms, 최대 12 ms(버퍼와 장치는 계산값). 여기에 왼손 소리 지연 30 ms가 더해짐
- 실행기가 어떻게 끝나도(강제 종료 포함) fluidsynth도 함께 끝남
- 스스로 소리가 나는 전자피아노는 그 소리 크기를 0으로. 그대로 두면 왼손이 두 번 들림
- 이어폰을 연주 중에 꽂으면 소리가 옮겨 가지 않을 가능성(**확인 필요**). 끝내고 다시 실행

### 맥 자판 (`sound keys`)

- 아래 두 줄 C2~B2(`Z S X D C V G B H N J M`), 위 두 줄 C3~G4(`Q 2 W 3 E R 5 T 6 Y 7 U I 9 O 0 P [ = ]`). 창에 배치 표시. 한글 상태여도 됨. 시스템 권한 불필요
- 자판 창이 앞에 있을 때만 소리가 남. 창 제목에 상태 표시. 다른 창으로 옮기면 누르던 음을 모두 끝냄
- 세기를 구분하지 못함. 모든 음이 세기 61(학습 자료 왼손의 중앙값)
- 맥 자판은 셋 이상을 함께 누를 때 어떤 조합의 마지막 자판을 읽지 못할 수 있음. 어느 조합인지는 **확인 필요**. 그때는 스페이스(페달)를 누른 채 하나씩 눌러 쌓음
- 학습용 녹음에는 세기가 있는 MIDI 건반 권장

## 정상일 때의 모습

| 때 | 화면 | 소리 |
|---|---|---|
| 실행 직후 | `입력: … \| 출력: … \| 모델 준비 중` | 없음 |
| 모델 준비 뒤(시간 미측정), 건반 | `왼손 소리 지연 30 ms. …`, `준비 완료. …` | 왼손을 칠 때까지 없음 |
| 모델 준비 뒤(시간 미측정), `fl` | `왼손 소리는 FL Studio 안에서 30 ms 늦춰야 …`, `준비 완료. …` | 왼손을 칠 때까지 없음 |
| 첫 왼손 음 | `왼손 입력을 받았습니다.` | 솔로 시작 |
| 왼손을 8초 쉼 | 변화 없음 | 악구가 끝나는 자리에서, 늦어도 10초에 멈춤. 다시 치면 바로 이어짐 |
| `fl`에서 MIDI Out이나 Layer를 선택해 둔 경우 | `솔로가 FL Studio를 거쳐 되돌아와 걸러 내고 있습니다. …` 한 번 | 변화 없음 |
| 왼손 없이 10초 | `10초 동안 왼손 입력이 없습니다. …` 한 번 | 없음 |

`왼손 소리는 FL Studio 안에서 …` 문구는 설정 여부와 관계없이 매번 표시.

## 표시와 끝내기

- 마음에 드는 솔로 직후 터미널 창에서 Enter. 직전 12초를 학습 구간으로 저장. FL Studio 자판으로 치는 중이면 터미널 창으로 옮긴 뒤 Enter
- 표시한 구간의 학습: `docs/PERSONALIZE.md`
- 끝내기: 터미널 창에서 Ctrl+C 한 번. 울리던 음을 최대 5초 안에 끝내고 기록 저장. 그사이 다시 눌러도 기록 유지
- Ctrl+Z, 터미널 창 닫기, 프로세스 종료(SIGTERM)도 같은 순서로 끝남. 강제 종료(SIGKILL)와 전원 차단은 예외이며, 울리던 음이 FL Studio에 남을 가능성
- 남은 음 끄기: FL Studio 도구 모음의 정지 단추 더블클릭, 또는 `Tools → Macros → Panic → Stop sound`(Cmd+H). 끄는 신호를 따르지 않는 플러그인이 있다는 사용자 보고 있음. 그때는 그 악기를 껐다 켬
- 정한 시간이 지나면 이유를 표시하고 종료. 끝난 뒤에는 `live solo left` 포트가 없어 MIDI 건반의 왼손 소리도 나지 않음
- 연주 중 건반 연결이 끊기면 10~20초 뒤 안내를 표시하고 울리던 음을 끝낸 다음 기록을 저장하고 종료. 10초 안에 다시 꽂은 경우 연결이 이어지는지는 **확인 필요**
- 연주 기록: `~/git_box/live_solo_sessions/<시각>.json`. 개인 자료이므로 저장소에 넣지 않음

## 문제가 있을 때

1. `준비 완료`가 나오지 않음
   - `MIDI 건반을 찾지 못했습니다`: 전원과 USB 연결 확인. 실행 중에 연결한 건반은 다시 실행해야 인식
   - `IAC 버스가 꺼져 있거나 없습니다`, `… IAC 버스를 찾지 못했습니다`: 공통 2번 확인
   - `이미 실행 중이거나 멈춰 둔 연주가 있습니다`: 다른 터미널 창의 연주를 Ctrl+C로 끝낸 뒤 다시 실행
   - `… 연결이 끊겨 끝냅니다`, `… 입력을 열지 못해 끝냅니다`: 모델 준비 중 건반이 빠진 상태. 다시 연결하고 실행
   - `…에 맞는 입력이 없거나 둘 이상입니다`: 문구에 나온 이름 가운데 하나만 가리키는 글자 지정
2. `왼손 입력을 받았습니다`가 나왔는데 솔로 소리가 없음
   - 솔로 악기 채널을 선택하고 직접 쳐서 소리 확인. 이때도 없으면 실행기가 아닌 FL Studio나 스피커 쪽 문제
   - Input `버스 2`와 솔로 악기의 `Input port`가 둘 다 7인지 확인. Input 목록에 없으면 `Refresh device list`
3. 왼손 소리가 없거나 이상함(MIDI 건반)
   - 없음: `live solo left` Enable, Port 8, 왼손 악기 `Input port` 8 확인
   - 30 ms 간격으로 두 번: 건반 자체의 Enable 해제
   - 오른손보다 먼저 울림: 건반이 FL Studio에 바로 들어가는 상태. 위와 같은 조치
   - 목록에 `live solo left`가 없음: 실행기가 `준비 완료` 상태인지 확인하고 `Refresh device list`. 그래도 없으면 FL Studio를 다시 실행
4. `10초 동안 왼손 입력이 없습니다`
   - MIDI 건반: 화면의 `입력:`에 적힌 이름이 지금 치는 건반인지 확인
   - `fl`: FL Studio 창이 앞에 있는지, 자판 아이콘이 켜졌는지, MIDI Out 채널에 자물쇠가 있는지, Output `AI In`과 MIDI Out의 Port가 둘 다 5인지 확인. 화면 문구는 MIDI Out 선택을 안내하지만, 잠금 방식에서는 자물쇠 확인이 우선
   - `fl`: 그래도 없으면 MIDI Out 채널을 직접 선택하고 다시 시도. 이때 들어오면 잠금 설정 문제
   - `fl`: 재생 단추를 눌렀을 때만 들어오면 FL Studio 버전 문제. 공통 1번 확인
5. `fl`에서 `Receive notes from`에 자판 항목이 없음: Layer 방식
   - Layer 채널 추가 → 모든 채널 선택 해제 → MIDI Out과 왼손 악기의 채널 선택등을 각각 오른쪽 클릭 → Layer의 `Set children` → Layer 채널 선택
   - 단점: 선택된 Layer로 솔로도 들어와 왼손 악기에서 겹쳐 울릴 가능성. 솔로 악기의 `Input port`를 비우고 채널을 `Receive notes from → 버스 2`로 잠가 줄어드는지 확인(**확인 필요**)
6. 솔로가 왼손 악기에서도 울리거나, 솔로 음이 두 번씩 울림
   - 빈 채널이 선택돼 있는지 확인. 솔로 악기나 왼손 악기를 선택하면 포트로 받은 음과 선택으로 받은 음이 겹칠 가능성
   - 한 악기에는 `Input port`와 `Receive notes from` 가운데 하나만 사용. 함께 쓰지 말라는 사용자 글 있음
7. `주의: 되돌아온 솔로가 왼손으로 들어오는 것 같습니다`: 솔로가 세기가 바뀐 채 돌아와 거르지 못한 상태
   - `Options → MIDI settings`의 `Link note on velocity to`가 `Velocity`인지, 그 옆 곡선이 직선인지 확인. `[none]`이면 모든 음이 세기 100으로 바뀜
   - Layer를 쓰면 Layer 자체의 음량이 전달되는 음에 적용됨. 세기 값이 바뀌는지는 **확인 필요**
   - 빈 채널을 선택하고 MIDI Out을 자판에 잠그면 되돌아오는 길 자체가 없어짐
8. 건반을 누르고 소리가 늦음: `Options → Audio settings`의 `Buffer length` 축소. 누르고 들리기까지의 시간은 이 값보다 짧아질 수 없음. 4,096샘플이면 약 93 ms
9. 자판을 치면 음 대신 여러 채널이 하나씩 울리거나 단축키가 실행됨: 자판 아이콘이 꺼진 상태. Cmd+T
10. FL Studio 자판으로 친 음이 계속 울림: 연주 중 플러그인 창을 조작하면 떼는 신호를 플러그인이 가져갈 가능성. 플러그인 설정의 `Keep focus`(예전 이름 `Don't allow stealing keyboard focus`) 선택
11. `sound`에서 소리가 없음
   - 실행할 때 `주의: 맥이 음소거이거나 …`가 나왔는지 확인. 소리 크기, 음소거, `시스템 설정 → 사운드 → 출력`의 장치 순서로 확인
   - `fluidsynth가 없어 …`, `음색 파일이 없어 …`: 문구에 적힌 자리에 파일이 있어야 함. fluidsynth는 `brew install fluid-synth`
   - 자판을 쳐도 `왼손 입력을 받았습니다`가 없음: 자판 창을 한 번 클릭

## 되돌아온 솔로 거르기

`fl` 방식에서 MIDI Out이나 Layer를 선택해 두면 솔로가 MIDI Out을 거쳐 입력으로 되돌아옴. 빈 채널을 선택하고 MIDI Out을 자판에 잠근 구성에서는 되돌아오지 않는 것이 정상. 실행기는 두 경우 모두 거르기 동작.

- 보낸 지 400 ms 안에 같은 음높이, 같은 세기로 들어온 음을 한 번만 제거. 뗀 신호는 제거한 음의 것만 제거
- 음높이나 세기가 다른 음은 기다림 없이 통과
- 남는 한계: 솔로와 같은 음높이, 같은 세기의 음을 그 솔로가 되돌아오기 전에 치면 친 음이 제거되고 되돌아온 음이 대신 통과(되돌아오는 시간만큼 늦음). 되돌아오는 길이 없는데 IAC 입력을 쓰면 그 음은 사라짐. 솔로와 다른 음역을 치면 해당 없음
- MIDI 건반 방식은 되돌아오는 길이 없어 거르지 않음

## 왼손 소리 지연 (HOLD)

온도 문자열의 아홉째 값(ms). 두 손을 같은 만큼 늦게 울려 오른손 계산 시간 확보. 실행기는 FL Studio 설정이 맞는지 알 수 없어 문구만 표시.

| 화면 문구 | MIDI 건반 | `fl` |
|---|---|---|
| `왼손 소리 지연 … ms` | `live solo left`를 Port 8로 받음 | 해당 없음 |
| `왼손 소리는 FL Studio 안에서 … ms` | 해당 없음 | 믹서 트랙 지연을 같은 값으로 |
| 없음(HOLD 0) | `live solo left`가 생기지 않음. 건반 자체를 Enable, Port 8 | 믹서 트랙 지연을 `Reset` |

`play.sh`는 온도 문자열을 넘기지 않음. 모델 폴더의 `temp.txt`, 없으면 `live_solo.py`의 기본값 사용. 직접 지정하는 명령(30 ms):

```
O=~/git_box; cd $O/wt_play
$O/t3_aria/.venv/bin/python -u -W ignore scripts/live_solo.py play $O/t3_aria/aria "$(cat $O/two_hand/best.txt)" auto auto 8 30 0.9/0.6/0/70/0/0/0/60/30
```

FL Studio 자판이면 `auto auto` 대신 `"AI In" "버스 2"`.

### MIDI 건반

HOLD가 0보다 크면 가상 포트 `live solo left` 생성. 받은 왼손 음과 서스테인 페달(CC 64)을 HOLD ms 뒤 같은 순서로 전달.

| Input 상태 | 들리는 결과 |
|---|---|
| 건반만 켬(설정 전) | 왼손은 바로, 오른손은 HOLD ms 늦게 |
| 둘 다 켬 | 왼손이 HOLD ms 간격으로 두 번 |
| 둘 다 끔 | 왼손 소리 없음 |

### FL Studio 자판 (`fl`)

왼손 악기의 소리를 FL Studio 안에서 HOLD ms만큼 지연. 하지 않으면 오른손이 왼손보다 HOLD ms 늦음. `live solo left` 포트는 만들지 않음(되돌아온 음이 HOLD 간격으로 끝없이 반복될 위험).

- 기본 방법: 믹서 트랙 지연의 `Set in ms (milliseconds)`. 양수는 그 트랙만 늦춤. 트랙 소리 전체가 이동하므로 원음이 섞이지 않음
- 연주는 보통 FL Studio 재생을 멈춘 채 진행. `Bypass track latency compensation`의 `When recording or not playing`은 재생 중이 아닐 때 이 지연을 건너뛰는 항목이므로 `Never` 사용. 기본값은 **확인 필요**
- 대신 쓸 방법: 왼손 악기의 믹서 트랙에 `Fruity Delay 3`. `Tempo Sync` 끔(1~1000 ms), `Time` 30 ms, `Dry` 0, `Feedback Level` 0, 필터·변조·`Diffusion` 끔. `Time`에 숫자를 직접 입력하면 다른 값이 된다는 사용자 보고가 있어 표시된 ms 값으로 확인
- 솔로는 IAC와 MIDI 입출력을 한 번씩 더 거치므로 30 ms를 넣어도 오른손이 조금 늦을 가능성. 실제 차이는 **확인 필요**. 오른손이 늦게 들리면 5 ms씩 증가

## 확인 상태

- 대역 모델과 가짜 포트로 통과: 포트 선택과 오류 문구, 첫 왼손 음까지 대기, 93 ms 뒤 되돌아온 솔로 제거, 세기가 바뀐 솔로 경고, Ctrl+C·SIGHUP·SIGTERM 뒤 남는 음 0과 기록 저장, 표시 구간 변환
- 왼손 지연 출력: 대역 모델과 가상 포트로 확인(HOLD 30, 60, 90 ms). 순서 유지, 누락 0, 종료 뒤 남는 음 0. HOLD 대비 추가 지연 9회 중앙값 0.3~1.5 ms, 최대 1~62 ms(다른 작업의 부하가 큰 상태)
- 실제 모델과 가상 포트(2026-12-25, 40초 × 2): 왼손 뒤 솔로까지 중앙 37·43 ms, 왼손 전부 전달, 지연 편차 중앙 1 ms 이하·최대 5 ms, 남는 음 0
- 최종 판정(실제 시간, 네 자료 × 180구간): 솔로까지 중앙 44~49 ms. `TWO_HAND_OVERFIT.md` 77절
- FL Studio에서 직접 관측(2026-10-01, 예전 런타임): `버스 2` Port 7의 음이 `Input port` 7인 Serum으로 출력, 같은 음이 선택된 채널에도 전달. `docs/phase1/TYPING_KEYBOARD_FL.md`
- 공식 매뉴얼로만 확인: 메뉴 이름, `Receive notes from` 잠금, 믹서 트랙 지연의 ms 지정, 버퍼 권장값, 모든 소리 끄기
- `sound`(2026-12-27, 대역 모델, 가상 건반, 진짜 fluidsynth를 소리 크기 0으로): 두 손 전달과 누락 0, Ctrl+C·창 닫기·SIGTERM·Ctrl+Z·SIGKILL 뒤 남는 fluidsynth와 음 0. 자판 창은 지어낸 자판 신호로 확인
- `sound`, 실제 모델(2026-12-27, 가상 건반의 화음 60초, 소리 크기 0): 솔로까지 중앙 39 ms·95% 56 ms·최대 65 ms. 보낸 음이 fluidsynth에 닿기까지 최대 0.8 ms, 빠진 음 0, 끊김 신고 0. 같은 자리 두 손의 차이는 중앙 6.0 ms·95% 10.4 ms·최대 12.8 ms(소리 길에서 생긴 것은 최대 3.8 ms, 나머지는 솔로 자리의 10 ms 단위 내림. FL Studio 방식도 같음)
- `sound` 미확인: 귀로 들은 소리와 두 손의 크기 균형, 실제 건반과 실제 자판, 자판 창이 저절로 앞에 오는지
- 미확인: 실제 건반, 현재 실행기의 FL Studio 경로, 빈 채널을 선택하는 구성 전체, 재생을 멈춘 상태의 믹서 트랙 지연, 재실행 뒤 포트 기억, FL Studio가 솔로를 같은 세기로 되돌리는지와 그 시간

## 근거

FL Studio 공식 온라인 매뉴얼(`https://www.image-line.com/fl-studio-learning/fl-studio-online-manual/html/` 아래)

| 내용 | 페이지 |
|---|---|
| 자판 아이콘, 정지 단추 더블클릭 | `toolbar_panels.htm`, `basics_controllers.htm`, `menu_options.htm` |
| 단축키의 맥 표기 | `basics_shortcuts.htm` |
| 채널 잠금, 믹서 트랙 지정 | `channelrack.htm` |
| Layer | `chansettings_layer.htm` |
| 믹서 트랙 지연 | `mixer_trackprops.htm`, `mixer.htm` |
| Fruity Delay 3 | `plugins/Fruity%20Delay%203.htm` |
| MIDI 설정, 세기 | `envsettings_midi.htm` |
| 플러그인 입력 포트 | `plugins/wrapper.htm` |
| 오디오 버퍼 | `envsettings_audio.htm`, `app_opt.htm` |
| 모든 소리 끄기 | `menu_tools.htm` |
| 버전별 수정 내역 | `WhatsNew.htm` |

IAC 드라이버: Apple [오디오 MIDI 설정 사용 설명서](https://support.apple.com/ko-kr/guide/audio-midi-setup/ams1013/mac)
