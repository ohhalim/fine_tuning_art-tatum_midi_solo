# 오디오로 함께 연주하는 AI + 소리를 MIDI로 바꿔 Serum으로 보내는 길

작성 2026-12-22. 조사만 함(다운로드·설치·GPU 사용 없음).
표기: [원문] 직접 열어 읽음 / [원문·요약기] 페이지를 요약 도구로 읽음 / [요약] 검색 결과만 봄 / [로컬] 이 맥의 파일에서 읽음 / [추정] 내 판단

## 0. 결론

1. **"왼손을 들으며 오른손 솔로를 쳐 주는" 역할을 실제로 한다는 증거가 있는 오디오 모델은 찾지 못함.**
2. 가장 가까운 것은 **Magenta RealTime 3(MRT3)**. 구글이 바이올리니스트와의 "즉흥 대위 듀엣"을 공식으로 적었음. 다만 상대가 선율(바이올린)이고, 역할 이름은 bass / drums / other뿐이며 solo·lead는 없음.
3. **M1 Max에서는 공식 8비트판이 실시간 경계에 걸침.** 메인 세션 기록 6회에서 프레임 중앙값 38.2~41.6 ms(한도 40 ms), 한도 초과 프레임 15~91%.
4. **공개된 4비트판이 이미 있음.** 다른 맥에서 프레임 시간이 12~40% 줄었음. 이 맥에 적용하면 약 23~37 ms로 추정되나 M1 Max 실측은 찾지 못함.
5. 소리를 MIDI로 바꾸는 일은 **출력이 정말 단선율일 때만** 간단한 피치 추적으로 가능. 여러 음이 섞이면 100 ms 안쪽의 믿을 만한 공개 도구를 찾지 못함.
6. 순서가 중요함. **소리가 청취를 통과하기 전에는 4비트·MIDI 변환·추가 학습을 할 이유가 없음.**

## 1. 핵심 질문: 솔로를 하는 증거가 있는가

| 모델 | 솔로·대화 증거 | 왼손 → 오른손 솔로 증거 | 판정 |
|---|---|---|---|
| **MRT3** | 공식 글: 초기판이 흉내만 내서 "musical dialogue and back and forth"를 하도록 밀었고, 무대가 "improvised contrapuntal duet"로 시작해 겹겹의 반주로 이어졌다고 설명 [원문] | 없음. 영상은 직접 보지 못함 | 반주가 본업, 선율로 주고받기는 가능성 있음 |
| LMDM (UCSD·MIT) | 색소폰·기타·첼로 연주자 3명이 약 1시간씩 사용. 기타리스트가 "follows you and accurately throws out new ideas"라고 평가 [원문·요약기] | 없음. 역할은 "생성 딜레이"(내 연주를 변형해 돌려줌) | 솔로 아님 |
| LiveBand (Sony CSL) | 없음. Slakh 스템 반주 [원문·요약기] | 없음 | 반주 |
| UCSD LDM + MAX/MSP | 없음. bass·drums·guitar·piano 중 빠진 스템 채우기 [원문·요약기] | 없음 | 반주 |
| StreamMusicGen | 없음. Slakh 반주 | 없음 | 반주 |
| RAVE / BRAVE | 해당 없음. 음색만 바꾸고 새 음은 만들지 않음 | 해당 없음 | 솔로 생성기가 아님 |

- MRT3 사용자 후기 중 "피아노 왼손을 치니 솔로를 해 줬다"는 글은 찾지 못함. Hacker News에는 해당 후기가 없었고, Reddit·YouTube·Discord는 제대로 열어 보지 못해 **없다고 단정할 수 없음**.
- 직접 써 본 글(MindStudio, 장르 약 20개)도 솔로는 평가하지 않음. 선율 장식이 많은 전통 음악이 더 약했다고 적음 [원문·요약기]. https://www.mindstudio.ai/blog/magenta-realtime-3-genre-test

## 2. MRT3 상세

| 항목 | 내용 | 확인 |
|---|---|---|
| 공개 | 2026-12-08. 가중치 공개(CC BY 4.0), 코드 Apache 2.0 | [원문] |
| 크기 | 2.3B. 실행용 8비트 `mrt3_base.mlxfn` 2.69 GB, 원본 체크포인트 9.47 GB | [원문] Hugging Face 파일 목록 |
| 입력·출력 | 입력은 소리. MIDI 입력 없음. 출력은 48 kHz 스테레오 소리 | [원문] |
| 역할 | bass, drums, other와 그 조합, 또는 지정 안 함 | [원문] 모델 카드 |
| 스타일 | 글 또는 **소리 예시** | [원문] |
| 시간 구조 | 40 ms마다 한 프레임. 320 ms 앞을 예측(처리에 160 ms, 입출력 여유 160 ms) | [원문] 공식 글 |
| 기억 | 입력 최대 40초, 자기 출력 최대 20초 | [원문] |
| 학습 자료 | 스톡 음악 약 7.1만 시간, 주로 기악 | [원문] |
| 공식 맥 사양 | Max 계열은 M2 이상, Pro 계열은 M3 이상. 저장소 표에 M1 Max 줄은 없음 | [원문·요약기] / [원문] |
| 추가 학습 | "Future updates will support supervised fine-tuning"(아직 공식 지원 없음) | [원문] README |
| 평가 수치 | 기술 보고서 예정. 아직 없음 | [원문] |

**구조상 한계** [계산]: 시각 t의 소리는 t−320 ms까지의 왼손만 듣고 만듦. 코드를 예고 없이 바꾸면 처음 320 ms는 새 코드를 모름. 초당 8음이면 약 2~3음.

### 2.1 속도

| 기기 | 판 | 프레임 시간 | 출처 |
|---|---|---|---|
| **M1 Max 24코어 GPU(이 맥)** | 8비트 | 6회 중앙값 38.2~41.6 ms, P95 40.7~55.3 ms, 40 ms 초과 15~91% | [로컬] `/Users/ohhalim/git_box/mrt3/out/*.json` (Python, 메인 세션) |
| M3 Max | 8비트 | P50 28~30 ms | [원문] vanch007 |
| M3 Max | 4비트 | P50 24.8 ms, P95 28.0 ms | [원문] vanch007 |
| M5 기본형 16 GB | 8비트 | 평균 46.3 ms, P95 49.3 ms | [원문] PawelLach |
| M5 기본형 16 GB | **4비트** | 평균 27.9 ms, P95 32.5 ms (1,499프레임) | [원문] PawelLach |
| M4 Air | GGUF Q4 | 약 85 ms(실시간 불가) | [원문] mrt.cpp |

- 4비트 절감 폭: M3 Max 약 12%, M5 약 40%. 이 맥 중앙값에 곱하면 **약 23~37 ms** [추정]. 폭이 넓어 실측 전에는 된다고 말할 수 없음.
- 세 값은 재는 프로그램과 입력이 달라 엄밀한 비교가 아님.
- FL Studio·Serum을 같이 켜면 더 느려질 수 있음 [추정]. 이 조합의 측정은 찾지 못함.
- 공식 지원 기기에서도 불일치가 있었음: MRT2 Base를 M3 Max 40코어에서 재니 평균 56 ms, 약 1초 주기로 튀었다는 이슈. 메인테이너는 40 ms 미만이라고 답함 [원문]. https://github.com/magenta/magenta-realtime/issues/39
- 저장소 이슈·PR 목록(최근 100개)에서 M1 Max로 MRT3를 돌린 보고는 찾지 못함.

### 2.2 4비트판

| 이름 | 크기 | 쓰는 곳 | 비고 |
|---|---|---|---|
| [PawelLach/magenta-realtime-3-base-4bit-mlx](https://huggingface.co/PawelLach/magenta-realtime-3-base-4bit-mlx) | 1.42 GB zip | 공식 Hello A2A 앱의 모델 폴더 | "Musical quality was not formally evaluated" |
| [vanch007/magenta-realtime-3-mlx-4bit](https://huggingface.co/vanch007/magenta-realtime-3-mlx-4bit) | 1.69 GB | 공식 Python·C++ | 측정표 있음 |
| [thepatch/Magenta-RealTime-3-GGUF](https://huggingface.co/thepatch/Magenta-RealTime-3-GGUF) | 1.77 GB + 코덱 0.25 GB | mrt.cpp | Max 칩 시험 안 됨 |
| 직접 만들기 | 원본 9.47 GB 필요 | `mrt mlx export --bits=4 --quantize-method=gptq` | 공식 문서에 명령 있음 [원문] |

모두 CC BY 4.0. 개인이 올린 변환본이므로 받을 때 해시와 출처 확인 필요.

### 2.3 추가 학습 시도

- **mrt.cpp의 MRT3 LoRA**(실험): 입력 스템과 목표 스템을 짝지어 학습. NVIDIA GPU용 JAX 필요. 기본 LoRA는 마지막 교차 주의층의 98,304개 값만 학습. 만든 사람이 "They have not shown reliable musical improvements in jam tests"라고 명시 [원문]. https://github.com/betweentwomidnights/mrt.cpp/blob/main/docs/LORA.md
- **MRT2용 학습 PR #95**(미병합): LoRA, MLX와 NNX 학습기, MT3로 피아노롤 조건 자동 생성. GPU에서 10~20분이라고 적음. MRT2 기준이며 AI 도움을 많이 받은 코드라고 작성자가 밝힘 [원문]. https://github.com/magenta/magenta-realtime/pull/95
- Hugging Face에 "finetune"으로 표시된 MRT3 항목 중 확인한 것은 사본이나 양자화판이었음. 솔로용 학습판은 찾지 못함.
- 학습 자료 후보: **JazzSAMBA**(2609.34931). 재즈 스탠더드 76곡, 피아노·베이스·드럼·관악 스템, 솔로 순서 표기, MIDI. 라이선스는 논문에서 확인 못 함 [원문·요약기]. https://arxiv.org/abs/2609.34931

## 3. 다른 오디오 모델

| 모델 | 가중치 | 맥 | 지연 | 추가 학습 | 라이선스 | 판단 |
|---|---|---|---|---|---|---|
| [LiveBand](https://arxiv.org/abs/2606.03803) | 논문에 공개 언급 없음. 데모만 | 언급 없음 | RTX 3090에서 단계당 43.6 ms(한도 92.9 ms) | 미제공 | — | 쓸 수 없음 |
| [LMDM](https://arxiv.org/abs/2605.22717) | 공개 확인 못 함(코드만, [저장소](https://github.com/ZacharyNovack/live-music-diffusion-models)) | 언급 없음 | 후처리 학습 뒤 약 30 ms(RTX 6000 Pro). 실제 공연 장치는 1초 미만 | 초기 학습 약 8 GPU시간 | 코드 MIT | 솔로 아님, 직접 학습 필요 |
| [UCSD LDM](https://arxiv.org/abs/2604.07612) | **공개**, 7.6 GB, [Zenodo](https://zenodo.org/records/19045462) | M2에서 시험함(MPS) | 한 주기 331~589 ms, 1.5초씩 전진 | 코드 있음(Slakh 약 100 GB) | 코드 MIT, 가중치 CC BY 4.0 | 돌 수는 있으나 반주, 코드 변화 반응이 1.5초 단위 |
| [StreamMusicGen](https://github.com/lukewys/stream-music-gen) | **공개**, 모델당 약 2.9 GB | 언급 확인 못 함 | 이번에 확인 안 함 | 코드 있음 | MIT | 반주 연구용 |
| [RAVE](https://github.com/acids-ircam/RAVE) / [BRAVE](https://github.com/fcaspe/BRAVE) | 코드 공개 | 이번에 확인 안 함 | BRAVE는 저지연 목적 | 가능 | 저장소별 확인 필요 | 음색 변환 전용 |
| Lyria RealTime | API | — | — | — | — | 2026-12-15 종료 보도 [원문·요약기, 2차 자료](https://www.aimusicpreneur.com/ai-tools-news/google-magenta-realtime-3-open-ai-accompanist-lyria-realtime-shutdown/) |
| [DEMON](https://github.com/daydreamlive/DEMON) | 여러 모델을 묶은 실행기 | RTX 5090 기준 수치 | — | — | AGPL-3.0 | 새 솔로 모델이 아님 |

arXiv에서 "accompaniment + real-time", "improvisation / jamming" 최신 목록을 훑었으나 하반기에 새로 나온 실시간 오디오 솔로 모델은 찾지 못함. 검색어 두 개 범위의 결과임.

## 4. 소리 → MIDI

| 도구 | 여러 음 | 실시간 | 지연 | 판단 |
|---|---|---|---|---|
| **[PESTO](https://github.com/SonyCSLParis/pesto)** (Sony CSL) | 아니오 | 예, 스트리밍 구현 공개 | 계산 10 ms 미만. 버퍼 보정 없이 약 70 ms 밀림 | 단선율이면 1순위. LGPL-3.0. 음 시작·끝 판정은 직접 만들어야 함 |
| [Basic Pitch](https://github.com/spotify/basic-pitch) | 예 | 아니오 | 2초 창 사용 [원문 코드] | 파일 변환용 |
| [NeuralNote v2](https://github.com/DamRsn/NeuralNote) | 예 | 아니오 | M1 Pro에서 small 약 3.5배속, 파일 처리 | 파일 변환용. MuScriptor 원본 가중치는 비상업(CC BY-NC) [요약] |
| [실시간 피아노 전사](https://arxiv.org/abs/2509.07586) (2025) | 예 | 연구용 | 엄격한 인과 조건에서 onset F1이 약 32~37로 크게 떨어짐 | 아직 부족 |
| [스트리밍 피아노 전사](https://arxiv.org/abs/2503.01362) | 예 | 예 | 380 ms [요약] | 100 ms 목표 초과 |
| [STRAdi](https://arxiv.org/abs/2612.01513) | 바이올린 | 인과 구조 | 초록에 지연 수치·코드 없음 | 악보 따라가기용, 목적이 다름 |
| [MIDI Guitar 3 / MIDI Wind 3](https://www.jamorigin.com/) | 기타는 예 | 예(상용) | 공식 첫 화면에 수치·가격 없음 | 합성음 입력 지원 여부 모름 |
| [A2M](https://apps.apple.com/np/app/a2m-real-time-audio-to-midi/id1569569145) | 아니오 | 예(AUv3) | 버퍼에 따라 다름 [요약] | 단선율 대안 |

### 판단 [추정]

- **단선율 리드면 피치 추적으로 충분할 가능성이 있음.** 초당 6~10음이면 한 음이 100~167 ms라서 음마다 판정할 시간이 있음.
- **시간도 맞출 수 있음.** MRT3는 320 ms 먼저 만들고 160 ms를 입출력 여유로 남김. 유선 오디오 장치라면 남는 시간으로 약 70 ms의 피치 추적 지연을 흡수할 여지가 있음. 측정한 값은 아님.
- **가장 큰 위험은 MRT3가 단선율로 나오지 않는 것.** `other`는 "나머지 악기" 역할이라 화음·패드·잔향이 섞일 수 있음. 이때 피치 추적은 틀린 음을 냄.
- 옥타브 오류, 같은 음 연타 누락, 세기 부정확도 예상됨.
- **MIDI 변환은 필수가 아님.** 설명 파일에서 소리 출력도 검토 대상이 됐으므로 MRT3의 신스 소리를 그대로 쓰는 것이 더 짧은 길.

## 5. 클라우드 GPU (제안만)

| 항목 | 값 | 확인 |
|---|---|---|
| RunPod RTX 4090 | 시간당 $0.89, 초 단위 과금 | [원문·요약기] https://www.runpod.io/pricing |
| RunPod RTX 5090 / H200 | $1.39 / $5.29 | 같은 페이지 |
| 하루 1시간 × 30일(4090) | 약 $27 + 저장 공간 | [계산] |
| 필요한 성능 | RTX 5070 노트북에서 Q4 P95 29.8 ms, RTX 4060 Ti 16 GB에서 약 12% 여유 | [원문] mrt.cpp, [Kokumum](https://huggingface.co/Kokumum/live-jam-mrt3-windows) |
| 원격 실측 | SSH로 다른 장비의 MRT3에 연결. 서버 밖 시간 P95 46 ms, 최소 여유 108 ms | [원문] mrt.cpp. 합성 입력, 거리 미기재 |
| 일본 리전 | "8~50 ms" 주장. 2025년 공지 기준 장비는 H200 | [원문] https://www.runpod.io/blog/runpod-apac-launch-fukushima |
| 미국·유럽 리전 | 아시아에서 150~200 ms | 같은 글 |

- 일본이면 160 ms 여유 안에 들어올 가능성이 있음. 미국·유럽은 어려움 [추정].
- 일본에서 RTX 4090을 실제로 빌릴 수 있는지는 확인 못 함. H200만 가능하면 시간당 $5.29.
- 무대에서는 인터넷이 끊기면 멈추므로 4비트 로컬이 먼저.

## 6. 제안 순서

**0단계. 메인 세션 MRT3 청취 결과 대기.** 6개 중 "다시 쓰고 싶다"가 0개면 이 길 전체 종료(사전 등록된 기준).

**1단계. 통과 시, 4비트로 실시간 확인(반나절)**
- 받을 것: PawelLach 4비트 1.42 GB(CC BY 4.0), Hello A2A 앱(크기 확인 못 함). 승인 필요
- 같은 왼손 클립을 8비트와 4비트로 만들어 들어 비교. FL Studio를 켠 상태로 10분 재생하고 끊긴 횟수 기록
- 기준 예: 40 ms 초과 프레임 1% 미만, 들리는 끊김 0회. 숫자는 시작 전에 확정

**2단계. 스타일을 글 대신 소리로 지정(1시간)**
- 지금 시험은 글 프롬프트 두 종류. MRT3는 소리 예시도 받으므로, 좋아한 릭과 비슷한 단선율 신스 리드 클립을 스타일로 넣는 비교는 추가 다운로드가 없음
- 스타일 예시는 음색·분위기를 옮기는 장치이며 Barry Harris의 음 선택까지 옮긴다는 근거는 없음

**3단계. MIDI 변환(반나절)**
- 이미 만든 WAV에 피치 추적을 걸어 Serum으로 재생하고 원래 소리와 비교. 실시간 구현 전에 끝낼 수 있음
- 음이 자주 틀리면 변환을 버리고 소리를 그대로 사용

**4단계. 왼손 → 오른손 LoRA(유료, 보류)**
- 피아노 연주를 나눠 왼손 소리를 입력, 오른손을 깨끗한 단선율 신스로 렌더한 소리를 목표로 학습. 목표가 단선율이면 3단계도 쉬워짐
- RTX 4090 몇 시간이면 수 달러 [추정]. 24 GB에 들어가는지와 필요한 시간은 모름
- 공개된 유일한 시도의 작성자가 효과가 확실하지 않다고 적었고, 우리도 Aria 왼손 어댑터에서 효과가 거의 없었으므로 1단계를 통과한 뒤에만 검토

## 7. 앞의 실패와 무엇이 다른가

| 앞의 실패 | MRT3에서 다른 점 | 그대로 남는 위험 |
|---|---|---|
| Aria 블록 마감(0.47초) 초과 | 40 ms 단위로 계속 생성, 320 ms 앞 예측을 학습 | 이 맥에서 8비트는 경계선 |
| 왼손 조건이 거의 안 먹힘 | 상대 소리를 듣고 맞추는 것이 원래 학습 목표 | 왼손만 있는 입력에 솔로를 낸다는 근거 없음 |
| 릭 이음새가 어색함 | 이어 붙이지 않고 연속 생성 | 선율이 밋밋하거나 패드로 빠질 수 있음 |
| 컴핑이 기계적 | 사용자의 실제 연주를 입력으로 사용 | — |
| AI가 새로 만든 선율은 거의 거절됨 | **다르지 않음** | 가장 큰 위험. 스톡 음악으로 배워 비밥·Tigran 어법을 기대할 근거가 약함 |

## 8. 모르는 것

- 이 맥에서 4비트의 실제 속도와 음질
- MRT3 `other`가 단선율 리드를 얼마나 안정적으로 내는지
- Reddit·YouTube·Discord의 실제 사용 후기
- 구글 데모 영상에서 AI가 얼마나 앞에 나서는지(영상을 보지 못함)
- 상용 MIDI Guitar 계열이 합성음 입력에서 잘 되는지, 가격과 지연

## 9. 주요 출처

- MRT3 글: https://magenta.withgoogle.com/magenta-realtime-3
- MRT3 앱·사양: https://magenta.withgoogle.com/mrt3
- 모델 카드: https://github.com/magenta/magenta-realtime/blob/main/MODEL-MRT3.md
- 가중치: https://huggingface.co/google/magenta-realtime-3
- 사용법: https://github.com/magenta/magenta-realtime/blob/main/docs/audio_to_audio.md
- 4비트 측정: https://github.com/vanch007/magenta-rt3-mlx/blob/main/reports/MRT3_VS_YUE2_MLX_BENCHMARK.md
- mrt.cpp: https://github.com/betweentwomidnights/mrt.cpp
- PESTO 논문: https://arxiv.org/abs/2508.01488
