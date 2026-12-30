# 실시간 재즈 즉흥연주 파트너

왼손으로 코드를 치면 AI가 오른손 솔로를 바로 이어서 연주하는 프로그램. 맥 한 대에서 실행되며, 피아니스트나 내 연주를 가르쳐 개인화하고, 디제잉용 드롭 솔로도 만듦.

- 입력: MIDI 건반, 맥 자판, 화면의 코드 단추
- 출력: 세럼·내장 악기 소리, 또는 FL Studio로 보내는 MIDI
- 모델: [Aria](https://github.com/EleutherAI/aria)(약 6.6억 파라미터)에 직접 만든 LoRA 어댑터를 붙여 MLX 8비트로 실행
- 기간: 2025-11 ~ 2026-12, 1인 프로젝트

> **지금 상태 (2026-12-30).** 연주, 스튜디오 화면, 개인화, 드롭 솔로 네 기능 모두 동작. 속도와 음의 규칙은 자동 시험으로 확인. **사람이 듣고 좋다고 확인한 기록은 아직 없음**(`quality_claimed: false`). 본인 녹음을 가르친 모델도 아직 없음.

---

## 1. 이 소스코드로 할 수 있는 것

| 기능 | 내용 | 실행 | 설명서 |
|---|---|---|---|
| 실시간 연주 | 왼손을 듣고 오른손 솔로를 한 음씩 생성. 왼손이 8초 쉬면 솔로도 멈추고, 다시 치면 이어짐 | `play.sh` | [LIVE_SOLO](docs/LIVE_SOLO.md) |
| 번갈아 솔로 | 정한 건반 위쪽을 내가 치면 AI는 쉬고, 멈추면 이어받음 | `SPLIT=72 play.sh` | [LIVE_SOLO](docs/LIVE_SOLO.md) |
| 곡에 맞춰 연주 | 틀어 놓은 곡의 빠르기를 적고 박을 네 번쯤 눌러 주면 솔로가 그 박을 따름 | `BPM=126 play.sh` | [DJ_SOLO](docs/DJ_SOLO.md) |
| 스튜디오 화면 | 웹 화면 하나에서 연주, 세럼 소리 편집, 피아니스트 선택, 학습 | `studio.sh` | [STUDIO](docs/STUDIO.md) |
| 개인화 | 내 양손 녹음 약 30분이나 고른 피아니스트를 학습. 나빠지지 않았을 때만 모델 교체, 한 번에 되돌리기 | `personalize.sh` | [PERSONALIZE](docs/PERSONALIZE.md) |
| 본인 확인 | 새 모델이 정말 나를 배웠는지, 다른 피아니스트 모델과 비교해 판정 | `personalize.sh whose` | [PERSONALIZE](docs/PERSONALIZE.md) |
| 드롭 솔로 | rekordbox에서 분석한 곡의 드롭 앞에 들어갈 솔로 32개를 만들어 순서를 매기고, 고른 것을 곡 파일에 넣어 저장 | `scripts/dj/make.py`, 스튜디오의 디제잉 화면 | [DJ_SOLO](docs/DJ_SOLO.md) |
| 자동 채점 | 솔로가 왼손과 어울리는지, 선율이 자연스러운지, 되풀이가 많은지, 박이 맞는지를 실제 연주 기준과 비교 | `scripts/solo_judge.py` | [실험 기록](docs/experiments/TWO_HAND_OVERFIT.md) |

## 2. 동작 방식

```mermaid
flowchart LR
    L["왼손<br/>건반 · 자판 · 화면"] --> P["live_solo.py<br/>친 음과 만든 음을 한 음열로"]
    P --> M["Aria + LoRA<br/>MLX 8비트"]
    M --> C["연주 규칙<br/>늦은 음 버리기 · 쉬기 · 화음"]
    C --> P
    C --> S["소리<br/>세럼 · 내장 악기 · FL Studio"]
    R["내 녹음 · 피아니스트 MIDI"] --> T["personalize.py<br/>LoRA 학습 약 300회"]
    T --> J{"실제 시간 채점"}
    J -->|합격| M
    J -->|미달| K["지금 모델 유지"]
```

- 양손 구분: 왼손은 피아노, 오른손은 기타 토큰으로 바꿔 한 음열에 넣음. 모델은 두 손을 다른 악기로 보고 오른손만 이어 씀
- 반응: 새 왼손 음이 들어오면 아직 울리지 않은 계획을 버리고 다시 만듦. 왼손 소리를 30 ms 늦춰 두 손을 맞춤
- 개인화: 큰 모델은 그대로 두고 작은 어댑터만 학습. 확인용 녹음을 따로 빼 두고, 채점에 떨어지면 교체하지 않음

## 3. 한 일

### 만든 순서

| 시기 | 한 일 | 얻은 것 |
|---|---|---|
| 2025-11 ~ 2026-09 | 1,340만 파라미터 Music Transformer 학습과 연주자별 LoRA, 마디 단위 실시간 실행기 | 데이터 구성과 학습량이 병목임을 확인. 연주자 차이가 귀에 들리는지는 확인되지 않음. [요약](docs/RESEARCH_SUMMARY.md), [당시 README](docs/archive/README_2026-10.md) |
| 2026-10 | 방법 재조사, Aria로 교체, MLX 스트리밍과 캐시 되돌리기 | 들은 후보 가운데 다시 쓰고 싶은 출력 없음. 짧은 학습과 릭 이어 붙이기 중단. [기록](docs/experiments/REALTIME_PARTNER_RESEARCH.md) |
| 2026-12-22 ~ | 양손을 구분해 배우는 방식으로 변경 | 지금 쓰는 기본 모델과 실시간 연주 |
| 2026-12-25 ~ | 개인화 전 과정, 스튜디오 화면, 드롭 솔로 도구 | 지금의 네 기능 |

### 해결한 문제

| 문제 | 원인과 해결 | 결과 |
|---|---|---|
| 한 시간 켜 두면 메모리가 계속 늘어남 | 계산 라이브러리가 쓴 메모리를 모아 둠. 한도 1 GB 지정. 소리 프로그램이 음마다 남기던 임시 데이터도 바로 치움 | 연주 프로그램 21분에 14 GB → 64분 뒤에도 2.2 GB. 소리 프로그램 음당 9.1 → 0.06 KB |
| 이어서 치면 솔로가 점점 높은 음으로 올라감 | 학습에 쓴 좋은 예와 나쁜 예의 음 높이가 치우침. 높이를 맞춘 짝으로 다시 학습 | 4분 연주 66번 중 22번 → 0번 |
| 원하지 않는 스윙이 섞임 | 같은 왼손 위의 솔로를 짝지어 덜 흔들리는 쪽을 가르침 | 스윙 비율 .46 → .32(이전 모델과 비교, 720구간) |
| 녹음을 배운 것인지 아무 피아니스트나 배운 것인지 모름 | 본인 녹음 일부를 빼 두고 다른 피아니스트 모델과 비교 | 본인 판정 4명 중 3명, 남을 본인으로 본 것 12번 중 2번 |
| 드롭 솔로가 쉬지 않고 꽉 참 | 만드는 수를 16개에서 32개로 늘리고 쉬지 않는 솔로를 뒤로 | 앞 순서 솔로 가운데 거의 쉬지 않는 것 .53 → .04(64자리) |

### 지금 기본 모델의 측정값

실제 시간 연주 720구간, 소리 없음, M1 Max 32GB. 통과율은 실제 피아니스트의 연주로 정한 기준을 넘은 구간의 비율.

| 왼손 | 화성 | 선율 | 박 | 되풀이 | 초당 음 | 반응 중앙값 |
|---|---|---|---|---|---|---|
| 실제 연주 | .91 | .86 | 1.00 | .91 | 5.5 | 48 ms |
| 코드만 누름 | .94 | .91 | .89 | .87 | 5.2 | 49 ms |

- 64분 연속 연주: 음 28,132개 가운데 늦어서 버린 음 0, 반응 중앙값 45 → 47 ms
- 화면, 세럼, 연주 프로그램을 함께 켠 64분: 솔로 27,293음과 왼손 3,947번 모두 전달, 버린 음 1, 반응 중앙값 47 → 46 ms. 소리 프로그램의 메모리만 미달이라 고친 뒤 18분을 다시 재 합격(151, 152)

### 시도했지만 채택하지 않은 것

기준을 실행 전에 적고, 미달이면 그대로 기록. [TWO_HAND_OVERFIT](docs/experiments/TWO_HAND_OVERFIT.md)의 실험 번호.

- 녹음을 30분에서 2시간쯤으로 늘리기: 본인 쪽으로 더 가지만 코드 왼손의 화성이 떨어짐(146)
- 같은 녹음을 세 배 오래 가르치기: 두 번 시험해 두 번 미달(116, 149)
- 본인의 음정 버릇을 고를 때 더하기: 되풀이만 늘어남(148)
- 두 솔로를 견주어 본인 쪽을 더 좋아하게 가르치기: 세 번 모두 미달. 박이 나빠짐(102), 효과가 거의 없고 화성이 떨어짐(104), 선율이 나빠지고 스윙이 늘어남(131)

## 4. 실행 준비

**모델 가중치, 학습 자료, 음원은 저장소에 없음.** 저장소만 받아서는 시험은 돌릴 수 있지만 연주는 할 수 없음. 학습 자료를 받는 곳은 [자료 출처](#자료-출처).

필요한 것

- Apple Silicon 맥(M1 Max 32GB에서만 확인), Python 3.12, Xcode 명령줄 도구, `ffmpeg`, `fluidsynth`
- [Aria](https://github.com/EleutherAI/aria) 저장소(`c2f67bc`)와 생성용 가중치, `mlx` 0.25.2, `torch`, `mido`, `python-rtmidi`
- LoRA를 합친 가중치. 학습은 `scripts/two_hand.py train`, 합치기는 `scripts/live_solo.py merge`
- 선택: 세럼, FL Studio, rekordbox 6

가중치 없이 되는 것

```bash
pip install torch numpy mido==1.3.3 pretty_midi tqdm safetensors
bash scripts/run_tests.sh              # 전체 시험(파일 140개). 가중치·GPU 불필요
bash scripts/run_tests.sh live_solo    # 하나만
```

연주(이 맥 기준). `재즈파트너.command`를 두 번 클릭하면 아래를 고르는 메뉴가 나옴

```bash
bash play.sh sound          # 건반으로 연주, 맥에서 소리
bash play.sh sound keys     # 건반 없이 맥 자판으로
bash studio.sh              # 웹 화면
bash personalize.sh dry     # 모델 없이 개인화 흐름만 확인(약 20초)
```

- 실행 파일은 [`scripts/launch`](scripts/launch)에 있는 사본. 실제로 쓰는 원본은 저장소 밖 `~/git_box/two_hand`
- 경로가 이 맥 기준(`/Users/ohhalim/git_box`)으로 적혀 있음. 다른 컴퓨터에서는 실행 파일과 `scripts/live_solo.py`, `scripts/personalize.py`, `scripts/studio/server.py`, `scripts/dj/make.py`의 경로 수정 필요

## 5. 코드 위치

| 위치 | 내용 |
|---|---|
| `scripts/live_solo.py`, `scripts/beat.py` | 실시간 연주와 박 맞추기 |
| `scripts/two_hand.py`, `scripts/contrast.py` | 양손 학습, 짝을 비교하는 학습 |
| `scripts/personalize.py`, `scripts/own_playing.py`, `scripts/record_takes.py`, `scripts/whose.py` | 개인화, 녹음 읽기, 녹음하기, 본인 확인 |
| `scripts/solo_judge.py` | 자동 채점 |
| `scripts/studio/` | 화면 서버, 웹 화면, 세럼을 여는 소리 프로그램(Swift) |
| `scripts/dj/` | 곡 분석, rekordbox 읽기, 솔로 만들기와 고르기, 곡에 넣기 |
| `tests/` | 단위 시험 1,300여 개 |
| `inference/`, `music_transformer/`, `archive/` | 2026년 9월까지의 Music Transformer 시기 코드 |

## 6. 아직 모르는 것

- 듣기에 좋은가. 지금 모델은 자동 채점만 거침
- 사용자 본인의 녹음으로 개인화했을 때의 효과. 지금까지는 피아니스트의 연주로 대신 시험. 그 효과도 크지 않고 사람마다 다름(음정과 음 간격 분포의 거리가 약 4분의 1 줄어듦, 거의 변하지 않은 사람도 있음). 다른 피아니스트를 배워도 거리가 줄기 때문에 본인만의 몫은 정해지지 않음(앞의 네 사람 8%p [−0, +14], 새 네 사람 44%p [+15, +57]). 자세한 값은 [PERSONALIZE](docs/PERSONALIZE.md)
- 실제 건반으로 오래 치는 상황, 실제 디제잉 장비에서의 동작
- 스튜디오, FL Studio, rekordbox를 함께 켠 채 한 시간 이상 연주할 때의 반응과 메모리

## 7. 다시 시작할 때

1. 양손 연주 약 30분 녹음: `재즈파트너.command` 5번. 여러 곡, 왼손 치는 방식 세 가지 이상
2. `personalize.sh read ~/git_box/recordings`로 점검
3. `personalize.sh` 실행. 본인 확인까지 약 1시간 45분, 합격하면 모델 교체
4. 새 모델로 직접 쳐 보고 판단

대신 시험하는 실험은 충분히 했으므로, 다음 개선은 본인 녹음에서 시작.

## 자료 출처

- 피아니스트 연주 MIDI: [PiJAMA](https://zenodo.org/records/8354955)(Drew Edwards, Simon Dixon, Emmanouil Benetos. [논문](https://transactions.ismir.net/articles/10.5334/tismir.162), TISMIR 2023). 재즈 피아노 녹음을 자동으로 옮겨 적은 자료, 피아니스트 120명 2,777곡
- 이용 조건: 배포 페이지 기준 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). 출처 표시, 비상업적 이용만 가능
- 위치: 배포 페이지에서 받아 저장소의 `midi_dataset/`에 풀기. git에는 올리지 않음. 2026-01-17부터 2026-12-30까지의 커밋에는 받은 파일이 남아 있으며 같은 조건을 따름

## 문서

- 사용 설명: [연주](docs/LIVE_SOLO.md) · [스튜디오](docs/STUDIO.md) · [개인화](docs/PERSONALIZE.md) · [드롭 솔로](docs/DJ_SOLO.md)
- 실험 기록: [양손 모델과 개인화 1~152](docs/experiments/TWO_HAND_OVERFIT.md) · [실시간 파트너 조사](docs/experiments/REALTIME_PARTNER_RESEARCH.md) · [D0~D4 연구 요약](docs/RESEARCH_SUMMARY.md)
- 전체 목록: [docs/README.md](docs/README.md)
