# 05. 이미 나온 제품·앱과 실제 협연 사례 (2026-12-22)

확인 수준: [원문] 공식 페이지·매뉴얼·README·소스를 직접 엶 / [요약] 검색 결과만 봄 / [추정] 근거에서 끌어낸 판단.
다운로드·설치·실행은 하지 않았습니다. **소리를 들어 본 제품은 하나도 없습니다.** 음질·솔로 품질 평가는 모두 남의 말이거나 추정입니다.

## 0. 결론

1. **"왼손 코드를 치면 재즈 솔로 MIDI가 실시간으로 나오는" 완제품은 찾지 못했습니다.** 조건을 하나씩 뺀 것만 있습니다.
   - 실시간 + 코드 입력 + MIDI 출력, 그러나 재즈가 아님: ChordPotion
   - 재즈 비밥 솔로 + MIDI, 그러나 코드표를 먼저 입력해야 함: Band-in-a-Box
   - 실시간 재즈 솔로 공연, 그러나 비공개: KAIST Scott, jam_bot
2. **새 갈래는 Dan Tepfer 방식입니다.** 모델이 솔로를 "작곡"하지 않고, 사람이 방금 친 음을 규칙으로 바꿔 즉시 되돌려 줍니다. 생성 대기 시간이 없고, 나온 음의 출처가 항상 사람입니다. 대신 비밥 솔로가 아니라 "손이 네 개인 피아노"에 가깝습니다.
3. **Band-in-a-Box에는 사용자가 좋아한 재료와 같은 종류가 있습니다.** 전문 피아니스트(Miles Black)가 친 오른손 솔로가 왼손 컴핑과 분리된 MIDI로 팔립니다. 스토어에서 무료로 들어 볼 수 있어, 돈을 쓰기 전에 판정할 수 있습니다.
4. 실제 공연 팀들은 AI에 자유 솔로를 통째로 맡기지 않았습니다. 역할·차례·재료를 미리 좁혔습니다(4절).

## 1. 제품 비교

| 제품 | 실시간 | MIDI 출력 | 솔로 | 맥 / FL Studio | 가격 | 재즈·비밥 평가 | 버전·날짜 | 확인 |
|---|---|---|---|---|---|---|---|---|
| **Band-in-a-Box 2026 Mac** | 아니요. 코드표를 넣고 생성. 솔로는 재생 직전 생성 가능 | 예(드래그) | **예.** MIDI Soloist, SuperTracks | 예 / **예(AU, 공식 안내 있음)** | Pro $129, MegaPAK $269, UltraPAK $469. 30일 환불 보장. 체험판은 못 찾음 | 제3자의 최근 평가를 못 찾음 | 플러그인 8.0, 2026판 | [원문] |
| ┗ MIDI SuperTracks Set 41 | 위와 같음 | 예 | **JazzBebopRH 260, JazzFastRH 190** 등 오른손 5종 | 위와 같음 | $29(표시 할인가 $15). BiaB 2024 이상 필요 | Miles Black의 실제 연주. 전부 스윙(Sw) 표기 | 2024판 포함분 | [원문] |
| ┗ Set 44 / Set 36 | 위와 같음 | 예 | 44: 리듬체인지·블루스 오른손 6종 / 36: **스윙 아닌 Bossa Ev 85·140 솔로** | 위와 같음 | 각 $29(할인가 $15) | 같음 | — | [원문] |
| **ChordPotion** | **예.** 들어온 코드를 바로 악구로 변환 | 예 | 악구·리프 수준 | 예(Intel·M1, AU/VST2/VST3) / **예(공식 표기)** | €49 / $57. 2027-01-03까지 20% 할인 코드 표시. **무료 데모 있음** | 공식 장르 목록에 재즈 없음 | 페이지에 버전 없음 | [원문] |
| Scaler 3 | 일부. 코드를 멜로디·아르페지오 "Motion"으로 변환 | 예 | 솔로 기능 없음 | 예 / 예 | $99(판매처). **무료 체험 있음** | 화성 도구 | 3.3 | [원문]+[요약] |
| IMPSY AUv3 | **예.** 멈추면 이어서 응답 | 예(가상 포트) | 일반 제어값 예측. 화성을 모름 | 예(M1, macOS 14+) / AU는 MIDI 프로세서. FL 미확인, 단독 앱+가상 포트 가능 | **무료** | 재즈 근거 없음. 기본 모델은 9차원 제어용 | 1.3 (11-15), 도구 v1.2.1 (2026-09-27), MIT | [원문] |
| Captain Plugins Epic(Captain Melody) | 아니요. 조·리듬을 골라 생성 | 예 | 팝 멜로디 | 예 / 미확인 | $99 | 재즈 언급 없음 | Epic 7 | [요약] |
| InstaComposer 4 | 아니요 | 예 | 일반 멜로디 | 예 / VST·VST3 | 확인 못 함 | 재즈 언급 없음 | 4 | [요약] |
| Roland Melody Flip(Sony CSL) | 아니요. 오디오를 분석해 제안 | 예 | 멜로디 제안 | 예(macOS 14+, VST·AU) / 이름은 없음 | Roland Cloud 무료 등급 포함 | 재즈 팔레트 확인 못 함 | 2026년 출시 | [원문] |
| Suno Studio 2.0 | 아니요 | MIDI 가져오기·편집은 됨. 내보내기는 출처가 엇갈림 | 오디오 생성 | 웹 / 플러그인 연결 없음(공식 도움말) | Premier 월 $30, 연간 결제 시 월 $24 | 미확인 | 2026-08-13, MIDI 개선 09-17 | [원문]+[요약] |
| Logic Pro 12 Session Players | 아니요. Chord Track을 따라감 | 예 | 반주(드럼·베이스·건반·신스) | 맥 / FL과 별개 | 확인 안 함 | 솔로 기능 없음 | 12.x (2026-01) | [요약] |
| Ableton Live 12.4 | 아니요. 클립 생성기 | 예 | 일반 생성기 | 맥 / FL과 별개 | 확인 안 함 | 재즈 장치 못 찾음 | 12.4 | [요약] |
| FL Studio 2026 | 아니요 | 예 | 전용 솔로 생성기 못 찾음. Gopher(보조), 코드 도구 | 이 맥에 2026판 있음 | 기존 사용자 무료 | — | 2026-07, 2026.1.2 | [요약] |
| Impro-Visor 10.2 | 솔로와 번갈아 치기(trading) 지원 | 예 | 예. 단선율 | 예(Java) | 무료, GPL-2.0 | 이미 조사함(#1735). 우리 규칙 엔진과 같은 계열이라 기대 낮음 | 저장소 마지막 갱신 2023-12 | [원문]+[요약] |
| JJazzLab 5.2.1 | 반주 | 예 | 없음 | 예 | 무료, LGPL-2.1 | 반주 전용 | 2026-04-13 | [원문] |
| Genius Jamtracks | 반주 | 확인 못 함 | 없음 | M1 가능 | $17.99~19.99 | 반주 연습용 | — | [요약] |
| JamEngine | 반주 | 파일 내보내기 | 없음 | **iOS만** | 무료 + $11.99 | — | 1.0.1 (3-08) | [원문] |
| Jazz Solo Creator | 아니요 | 언급 없음 | 기타 비밥 솔로 | M1 표시, 미검증 | $1.99 | 4.3/5(7명). "멜로디 같지 않다"는 후기 | 2022-02 | [원문] |
| Neural Notes(MIT) | 예 | 언급 없음 | AI와 주고받기 | 웹 | 표시 없음 | 재즈·코드 지원 언급 없음 | IUI 2026 | [원문] |
| WaveDNA Liquid Music | 아니요 | 예 | 일반 | 맥, Apple Silicon 확인 못 함 | $129(묶음) | — | 1.8 | [요약] |

찾지 못했거나 확인하지 못한 것: Melodya, Riffer 최신판, Session Band 재즈, Orb Producer의 2026 가격(2022년 £127만 확인), iReal Pro의 솔로 기능.

### Band-in-a-Box를 자세히

매뉴얼에서 확인한 것 [원문]:
- Soloist는 "솔로 아이디어 데이터베이스"(ST2/ST3)에서 악구를 골라 코드에 맞춥니다. **악구 길이, 악구 사이 쉼, outside 정도, 8분음표 간격(스윙을 펴는 값), 한 박 최대 음 수**를 조절합니다.
- "Prefer Long phrases" 옵션이 있어 이음새 수를 줄일 수 있습니다.
- 4마디씩 주고받는 Trade 모드가 있습니다.
- **Solo Wizard**: 사람이 아무 건반이나 치면 프로그램이 "현재 Soloist 스타일의 맞는 음"으로 바꿔 냅니다. 리듬·프레이징은 사람, 음높이는 기계입니다. 3절 2안의 근거입니다.
- MIDI Chord Detection은 코드표 **입력**용입니다. 연주 중 코드를 따라가는 기능이 아닙니다.

우리 실패와의 관계: "실제 조각 이어 붙이기"와 원리가 같은 계열입니다. 다른 점은 한 연주자가 코드 진행 위에서 길게 친 연주를 쓴다는 것뿐입니다. 이음새가 정말 나은지는 들어야 압니다 [추정].

출처: [가격](https://www.pgmusic.com/bbmac.packages.htm), [매뉴얼 9장](https://www.pgmusic.com/manuals/bbm2026full/chapter9.htm), [매뉴얼 13장](https://www.pgmusic.com/manuals/bbm2026full/chapter13.htm), [SuperTracks 목록·데모](https://www.pgmusic.com/addons.supertracks.php?os=mac), [FL Studio 안내](https://www.pgmusic.com/bbmplugin/fl-studio), [플러그인 8.0](https://www.pgmusic.com/bbmac.plugin.htm)

## 2. Dan Tepfer — 규칙으로 변형해 응답하는 방식

### 구조 [원문]
- 디스클라비어 건반 → MIDI → 노트북의 **SuperCollider**(규칙) → 같은 피아노가 연주. 화면은 Processing.
- 신경망을 쓰지 않습니다(2017 인터뷰). "음악 자체가 아니라 음악이 작동하는 방식을 쓴다"고 말합니다.
- "반응은 항상 내가 친 것의 변형이다", "내가 패턴을 치지 않으면 피아노도 패턴을 치지 않는다".
- 무작위를 피합니다. 응답이 내 연주와 분명히 이어져야 사람과 칠 때처럼 반응할 수 있다고 설명합니다.
- 2025-11-15 카네기홀 Natural Machines 2.0에서는 같은 구조로 오케스트라 악보까지 실시간 생성했습니다. 페달 12개와 아이패드 2대로 규칙·음역·루프를 연주 중에 바꿉니다. **건반 일부만 컴퓨터에 들어가게 나누는 기능**도 있습니다.

### 곡별 규칙

| 곡 | 규칙 | 확인 |
|---|---|---|
| All The Things You Are | 옥타브 위 캐논. 친 음을 일정 시간 뒤 +12로 반복 | [원문] 본인 블로그 코드. 지연이 약 한 마디라는 것은 평론 |
| Demonic March | 단9도 간격의 여러 성부 캐논 | [원문] 리뷰 |
| Inversion | 친 음을 건반 반대편에 거울처럼 뒤집어 연주 | [원문] 리뷰 |
| Intervals I / Industrial | 친 음마다 같은 음정을 건반 전체로 쌓음 | [원문] 리뷰 |
| Looper / Tremolo | 일정 시간 반복 / 친 음으로 음의 바탕을 깖 | [원문] 리뷰 |
| **Constant Motion** | **왼쪽에서 친 코드가 오른쪽 끝까지 스스로 굴러가면 어떻게 되는가** | [원문] 리뷰. 세부 규칙은 공개 자료에서 못 찾음 |

Constant Motion은 우리 배치(왼손 코드 → 오른손 음역)와 가장 가깝습니다.

### 코드 공개 여부
- 전체 프로그램은 공개되지 않은 것으로 보입니다(못 찾음).
- **옥타브 캐논 코드는 본인 블로그에 있습니다** [원문]. 핵심은 `interval = 12`, `delay = 0.3초`, 음을 받으면 지연 뒤 `num + interval`을 내보내는 것뿐입니다. 맥 IAC 버스로 다른 음원에 보냅니다.

### 같은 방식의 공개 프로젝트: Disklavier Lab
- [pixdrzwi/disklavier-lab](https://github.com/pixdrzwi/disklavier-lab). 폴란드 피아니스트 Tomasz Kaczmarek이 AI 도움으로 만들었고 2026-12-06에 올라왔습니다. TypeScript, 맥 + Chrome Web MIDI. **라이선스 표기가 없어 코드를 가져다 쓰면 안 됩니다.** 별 0개, 사용 후기 없음 [원문]
- 소스에서 확인한 모듈 [원문]:
  - Canon: 성부 1~4개, 성부마다 지연·이조·세기·길이 비율. 건반을 뗀 뒤 음을 예약하므로 긴 음에는 늦게 반응
  - Harmonizer: 음정·음계·코드·거울(축 62)
  - Interpreter: 악구가 끝나면 역행·뒤집기·이조·리듬 변형·마르코프로 답하고, 원래 연주와의 거리를 조절
  - Oracle: Factor Oracle(OMax 원리)로 방금 친 음을 재조합
  - Melody: 코드를 듣고 단선율 생성. **일정한 간격으로만 음을 내므로** ReaLchords 때와 같은 "8분음표만 이어짐" 거절이 예상됨 [추정]
  - Notochord·Somax2 연결부. 제작자도 Notochord 추론은 실행해 보지 않았다고 적음

### 우리 실패와 무엇이 다른가 / 위험
- 다름: 추론이 없어 마감 초과가 생길 여지가 거의 없습니다. 코드 인식 없이도 사람이 친 음에서 출발합니다. 이음새 문제는 조각을 붙이지 않으므로 생기지 않습니다.
- 다름: 리듬이 사람의 타건에서 나옵니다. 홀수 박자·모티프 이동·오스티나토가 중심인 티그랑 쪽 어법과 맞습니다 [추정].
- **위험: 비밥 솔로 라인은 나오지 않습니다.** "솔로가 아니다" 또는 "기계적"이라는 답이 나올 수 있습니다.
- **위험: 왼손이 블록 코드만 치면 결과도 빈약합니다.** Tepfer는 양손으로 선율까지 칩니다. 왼손으로 리프를 쳐야 합니다.

출처: [카네기홀 노트](https://dantepfer.com/blog/?p=1454), [수업·코드](https://dantepfer.com/blog/?p=1225), [Engadget](https://www.engadget.com/2017/08/29/reprogramming-the-piano/), [LPR 인터뷰](https://lpr.com/interview-dan-tepfer-talks-natural-machines-more/), [Nextbop 리뷰](https://nextbop.com/blog/dan-tepfer-natural-machines-album-review), [arteidolia 평론](https://www.arteidolia.com/performative-agency-in-natural-machines/)

## 3. 우리에게 적용할 시험안

### 1안. 왼손 음을 오른손 음역으로 변형 (Tepfer식)
- 만들 것: 작은 MIDI 스크립트 하나. 모델·GPU·새 데이터가 필요 없습니다. 아래 규칙은 공개된 설명을 우리 배치에 맞춘 것이고, Tepfer의 실제 코드가 아닙니다 [추정].
  - A 굴러가기: 누르고 있는 왼손 음을 옥타브씩 올리며 초당 6~10음으로 오른쪽까지 이동. 새 코드가 오면 방향 전환
  - B 지연 캐논: 왼손 리프를 두 옥타브 위에서 점8분음표 뒤에 반복
  - C 거울: 왼손 움직임을 축(예: 62)을 기준으로 뒤집어 동시에 연주
- 출력은 IAC 버스 → FL Studio → Serum.
- 첫 시험: 사용자가 왼손 리프를 직접 치면서 A·B·C를 각 1분씩 연주. 미리 만든 파일을 듣는 시험이 아니라 **치면서** 판정합니다.
- 질문은 하나: "이걸로 더 치고 싶은가."
- 중단 기준(시험 전에 확정할 것): 세 규칙 모두 "아니다"면 이 갈래를 닫습니다.

### 2안. 리듬은 사람, 음은 실제 릭 (Solo Wizard식)
- 왼손은 코드, 오른손은 아무 건반이나 두드립니다. 두드릴 때마다 사용자가 좋다고 한 릭(Barry Harris 등)의 다음 음이 나옵니다. 악구 길이·쉼·강약은 사람이 정합니다.
- 다른 점: 지난번 거절 이유였던 "이음새"와 "기계적"은 **타이밍을 기계가 정해서** 생겼을 수 있습니다 [추정]. 여기서는 사람이 정합니다.
- 한계: 오른손을 쓰므로 "AI가 오른손을 대신 친다"는 목표에서 한 걸음 물러납니다. 사용자에게 먼저 물어야 합니다. 코드가 바뀔 때 릭을 어떻게 옮길지도 남습니다.
- 근거: BiaB Solo Wizard [원문].

### 3안. Band-in-a-Box 오른손 솔로를 미리 뽑아 함께 연주
- 고정된 코드 진행으로 오른손 MIDI를 여러 벌 생성하고 FL에서 Serum으로 재생, 사용자는 왼손을 칩니다. 실시간 AI는 아니지만 3분 영상은 만들 수 있습니다.
- **돈 쓰기 전 시험: [SuperTracks 페이지](https://www.pgmusic.com/addons.supertracks.php?os=mac)에서 Set 41 `JazzBebopRH Sw 260`, `JazzFastRH Sw 190`, Set 36 `Soloist Bossa Ev 140`의 Listen을 듣고 판정.** 싫으면 여기서 끝냅니다.
- 좋을 때만 Pro $129 + 세트 $15~29. 30일 환불 보장. 내려받는 크기는 확인하지 못했습니다.
- 라이선스: 생성한 MIDI를 **모델 학습에 써도 되는지는 확인하지 않았습니다.**

### 무료 데모 직접 링크 (스토어 페이지에 걸린 주소, 밴드와 함께 연주한 버전. 듣지 않았음)

| 스타일 | 링크 |
|---|---|
| Piano, Soloist JazzSwingRH Sw 110 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4833band.m4a |
| Piano, Soloist JazzSwingRH Sw 140 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4835band.m4a |
| Piano, Soloist JazzRhythmChangesRH Sw 140 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4847band.m4a |
| Piano, Soloist JazzMinorBluesRH Sw 140 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4697band.m4a |
| Piano, Soloist JazzBebopRH Sw 260 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4557band.m4a |
| Piano, Soloist JazzFastRH Sw 190 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4571band.m4a |
| Piano, Soloist Bossa Ev 085 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4345band.m4a |
| Piano, Soloist Bossa Ev 140 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/4348band.m4a |
| Piano, Soloist RhythmChangesMiles Sw 140 | https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/3509solo.m4a / https://nn.pgmusic.com/pgfiles/audio/realtracksdemos/3509band.m4a |

### 곁가지: ChordPotion 무료 데모
- 왼손 코드를 받아 바로 MIDI 악구를 내는 유일한 상용 확인 제품입니다. FL Studio에서 됩니다. 재즈가 아니어서 최종 해법으로 보지 않습니다. "코드 → 즉시 응답"이라는 느낌 자체가 좋은지 보는 용도입니다.

## 4. 실제 협연 사례

| 사례 | 방법 | 공개 | 배울 점 | 확인 |
|---|---|---|---|---|
| **KAIST Scott·Deepocket**, 자라섬 2026-10-09~11 | Scott: 악보와 실제 연주를 실시간 대조해 위치를 찾고, 정한 순간에 이어받음. **일부 무대에서만** 앞 연주를 반영한 새 솔로 생성. Deepocket: 피아노에 맞춰 베이스·드럼 실시간 생성. 12명, 12공연, 26곡 | 논문·코드 못 찾음 | 솔로보다 **이어받는 시점**에 공을 들임 | [원문] |
| **Jordan Rudess + jam_bot** | 언어모델을 본인 연주로 미세조정. 2024-09 첫 공연, 2026-10-03 MIT에서 2회 공연 예정 보도 | 플러그인·상용판 못 찾음 | 연주자 본인 데이터, 역할별 모델 | [요약] |
| **Agents in Concert**, IUI 2026 (MIT) | VampNet·Somax2·jam_bot을 재즈 연주자와 두 달 공동 설계. 관객 97명, 3곡 | 페이지에 코드 링크 없음 | 곡마다 시스템과 역할을 따로 맞춤 | [원문] |
| **Charles Yang + Magenta RealTime 3** | 오디오 모델이 바이올린을 듣고 반주. 초기판이 흉내만 내서 "답하는" 쪽으로 바꿈 | 가중치 공개 | 메인 세션에서 시험 중이라 다루지 않음 | [요약] |
| **Marco Fiorini + Somax2** | 연주 말뭉치를 재조합. 2025-12-05 IRCAM에서 Somax2 + 디스클라비어, Joëlle Léandre와 공연 | GPL-3.0, v2.7.0(2025-03-25). Max 필요 | 자유즉흥 중심. 빠른 비밥 진행 근거 없음 | [요약], 버전은 [원문] |
| **David Dolan + Oded Ben-Tal** | 피아노 소리를 듣고 변형·합성으로 응답. Dolan 독주 녹음으로 개발 | 공개 소프트웨어 확인 못 함 | 처음엔 부적합을 증명하려던 연주자가 계속 협연 | [요약] |
| **Dan Tepfer** | 2절 | 캐논 예제만 | 규칙을 몸에 익힌 뒤 그 제약 안에서 즉흥 | [원문] |
| **Aria-Duet** (NeurIPS 2025) | 페달로 차례를 넘기는 디스클라비어 듀엣 | 이미 조사함 | 동시 연주가 아니라 차례 주고받기 | [요약] |
| **Yamaha / Roland / Sony** | Yamaha는 연구 시연, Roland는 Melody Flip | — | 피아니스트와 실시간 즉흥하는 2026 제품은 못 찾음 | [요약] |

공통점 [추정]: 성공한 무대는 "코드만 주면 끝없이 솔로"가 아닙니다. 차례(Scott, Aria-Duet), 규칙(Tepfer), 곡별 역할(MIT)로 범위를 좁혔고, 사람이 여러 번 연습했습니다. 우리는 **연습 없이 파일을 듣고 좋다/아니다**를 물어 왔으니 평가 조건이 다릅니다.

출처: [KAIST](https://news.kaist.ac.kr/news/html/news/?mode=V&mng_no=68250), [헤럴드](https://biz.heraldcorp.com/article/10904472), [Agents in Concert](https://www.media.mit.edu/publications/agents-in-concert/), [jam_bot 10-03](https://www.media.mit.edu/events/jordan-jam_bot-oct3/), [MRT3 기사](https://rits.shanghai.nyu.edu/ai/magenta-realtime-3-listens-and-plays-along-320-ms-ahead/), [Improtech 프로그램](https://www.ircam.fr/media/uploads/events/saison%202025-2026/improtech/programme-improtech.pdf), [Somax2](https://github.com/DYCI2/Somax2), [Dolan·Ben-Tal](https://aec-music.eu/media/2024/12/Ben-Tal-Oded-and-Dolan-David.pdf)

## 5. 개인 프로젝트와 사용자 후기

| 프로젝트 | 내용 | 판단 | 확인 |
|---|---|---|---|
| [disklavier-lab](https://github.com/pixdrzwi/disklavier-lab) | 2절 | 설계 참고만(라이선스 없음) | [원문] |
| [IMPSY](https://github.com/cpmpercussion/impsy) | 내 연주를 기록해 작은 모델을 학습하고 멈추면 응답. MIT | 화성·다성 구조가 없어 재즈 솔로엔 부적합 [추정] | [원문] |
| [napanto/jazz-piano-performance-modeling](https://huggingface.co/napanto/jazz-piano-performance-modeling) | Aria를 PiJAMA로 미세조정. 실시간용 MLX 판 포함. 비상업 라이선스 | 기존 조사 문서에서 이름을 찾지 못한 새 항목. 재즈 Aria라는 점은 새롭지만 **Aria 실시간 마감 문제는 그대로**. 청취·지연 결과 없음 | [원문] |
| [PIanoAI](https://github.com/schollz/PIanoAI) | 피아노를 배우며 응답 | 2018년 이후 갱신 없음 | [원문] 메타데이터 |
| [JazzICat](https://github.com/kosmasK/JazzICat) | 솔로에 맞춘 반주(반대 방향) | 2020년 이후 갱신 없음 | [원문] 메타데이터 |
| [llmjam](https://github.com/logicmoo/llmjam) | 마이크 선율 → LLM → MIDI 답 | 코드 진행 처리 못 찾음 | [요약] |
| NanoMaestro, Notochord | 이미 조사함 | — | — |
| "125M 피아노 자동완성" | [기사](https://techbytes.app/posts/on-device-piano-autocomplete-llm-125m-model-2026/)에 이름·링크·라이선스가 없음 | 근거 부족. 쓰지 않음 | [원문] |

**후기는 거의 찾지 못했습니다.** Reddit 글은 검색에 나오지 않았고, Band-in-a-Box MIDI Soloist의 재즈 품질에 대한 최근 독립 평가도 없었습니다. 공식 홍보 문구를 품질 근거로 쓰면 안 됩니다.

## 6. 버릴 것

| 대상 | 이유 |
|---|---|
| Scaler, Captain, InstaComposer, Melody Flip, Liquid Music, Orb | 작곡 보조. 실시간 재즈 솔로 기능을 확인하지 못함 |
| Logic Session Players, JJazzLab, Genius Jamtracks, JamEngine, iReal Pro | 반주 쪽. 우리와 역할이 반대 |
| Ableton·FL 내장 생성기 | 실시간 솔로 기능 못 찾음 |
| Suno Studio | 실시간 아님, 유료, DAW 연결 없음 |
| IMPSY 기본 모델 | 화성을 모름 |
| Impro-Visor | 우리가 이미 거절한 규칙 솔로와 같은 계열 |
| jam_bot, KAIST Scott | 살 수도 받을 수도 없음 |

## 7. 확신이 낮은 부분
- 1안이 사용자 취향에 맞는지: 근거는 티그랑 어법과의 유사성뿐입니다.
- Band-in-a-Box 오른손 솔로의 이음새: 듣지 않았습니다. 원리는 이미 거절된 "조각 이어 붙이기"와 같은 계열입니다.
- ChordPotion의 라이브 입력 지연과 맥 FL Studio 2026 동작: 공식 페이지 문구만 봤습니다.
- 가격은 2026-12-22 표시 기준이고 할인 기간이 섞여 있습니다.
- Constant Motion·Triad Sculpture의 정확한 규칙은 공개 자료에서 찾지 못했습니다.
