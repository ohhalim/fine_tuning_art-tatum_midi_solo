# 04. 신경망이 아닌(또는 혼합형) 즉흥 연주 시스템

작성 2026-12-22. 조사와 읽기만 했습니다. 프로그램 설치·실행, 모델·데이터 다운로드, GPU 사용은 없습니다. 읽기용으로 논문·설명서 PDF만 임시 폴더에 저장됐습니다.

확인 수준: **[원문]** 논문·공식 문서·저장소를 직접 읽음 / **[요약]** 검색 결과나 발췌만 봄 / **[2차]** 다른 글이 인용한 것을 읽음 / **[추정]**

---

## 0. 결론 먼저

1. **"음·박 단위로 재조합하면 이음새가 해결된다"는 블라인드 청취 근거는 찾지 못했습니다.** 오히려 재즈 연주자들이 같은 계열 시스템에 우리 사용자와 거의 같은 불만을 말한 기록이 여러 개 있습니다(2절).
2. 다만 **우리가 한 것과 이 계열이 하는 것은 실제로 다릅니다.** 우리 방식에는 문맥 겹침, 박 위치, 템포 맞추기가 빠져 있었습니다(1절). 그래서 "이미 실패한 것과 같다"고 버릴 단계는 아니고, 하루짜리 시험 하나로 가를 수 있습니다.
3. **Barry Harris 규칙 엔진은 공개 구현을 하나 찾았습니다**(브라우저 실행, 설치 없음). 규칙만으로 만든 라인을 청취 평가한 자료는 찾지 못했습니다. 만들기 전에 10분 들어 보고 결정하면 됩니다.
4. 지금 바로 MIDI로 실시간 연주까지 되는 완성품은 Somax2입니다. 코드 진행을 따라가는 비밥보다 자유로운 질감 쪽에 맞는 도구라는 점이 약점입니다.

---

## 1. 우리 "릭 이어 붙이기"(#1846)와 무엇이 다른가

우리 쪽은 저장소의 `docs/experiments/LICK_CHAIN.md`를 직접 읽었습니다 [원문].

| 항목 | 우리 #1846 | 요소 단위 계열(Somax2, ImproteK/Djazz, Continuator, Virtuoso) |
|---|---|---|
| 재료 단위 | 릭 하나(8~24음) | 음 사이 구간(Somax2), 박(ImproteK·Djazz), 음(Continuator·Virtuoso) |
| 이음 조건 | 앞 릭 끝 음과 7반음 이내 + 코드 적합 규칙. **앞뒤 음 패턴이 겹치는지는 보지 않음** | 직전 몇 음(또는 박 라벨)이 말뭉치 다른 곳에도 똑같이 있을 때 그 자리로 건너감 |
| 이음 빈도 | 6줄에 릭 41개. 8마디(15초)에 약 7개, **약 2초마다 한 번** | 조절값. Somax2는 `Continuity` > 1이면 덜 건너뜀 |
| 박 위치 | 8분음 격자 아무 데나 시작. **원래 강박·약박 위치를 버림** | Djazz는 박 번호로 색인. Somax2는 박 위상이 안 맞는 후보를 제거하거나 감점 |
| 템포 | 원래 음 간격을 그대로 두고 128 BPM 반주 위에 놓음. **반주와 템포가 맞지 않음** | 박 기준 저장 또는 입력 템포에 맞춤 |
| 이조 | 함 | 함 |

- Somax2 슬라이스·연속성·박 위상: [사용 설명서 PDF, 저장소](https://github.com/DYCI2/Somax2) [원문]
- Djazz는 최대 연속 길이에 닿으면 접미사 링크를 따라가 라벨이 맞는 상태를 찾고, 없으면 **무작위 상태**로 갑니다: [Djazz 문서](https://repmus-docs.github.io/DjazzDocs/3_api/5_improvisation/2_factor_oracle.html) [원문]

**#1846 결과를 읽을 때 주의할 점** [원문]
- "다시 쓰고 싶다" 2개(5B, 6B)는 둘 다 릭 연결 쪽이었습니다. Aria는 0개였습니다.
- "이음새가 어색함" 4회 중 2회는 릭을 잇지 않는 Aria 쪽에 붙었습니다. 이음새 하나만의 문제라고 단정할 수 없습니다.
- 왼손이 규칙으로 만든 촘촘한 화음이었습니다. 두 쪽 모두의 인상을 낮췄을 수 있습니다.
- 박 위치와 템포가 어긋난 것이 "기계적" 평가에 얼마나 기여했는지는 측정한 적이 없습니다 [추정: 기여했을 가능성이 있음].

---

## 2. 이음새를 실제로 더 잘 푸는가: 근거 대조

### 불리한 근거

| 출처 | 시스템 | 내용 | 수준 |
|---|---|---|---|
| [Chemillier & Nika 2015](https://journals.openedition.org/ethnomusicologie/2496?lang=en) | ImproteK(박 단위) | 재즈 피아니스트 Bernard Lubat, "All the Things You Are": 문제는 리듬이 아니라 **"음과 음 사이의 연결이 없다"**(c'est la liaison entre les notes qui n'est pas là), 이음이 "뻣뻣하다"(raides) | [원문] |
| 같은 글 | ImproteK | 코드 진행에 맞는 가장 긴 조각을 찾으면 원래 연주에 가깝고, 짧은 조각이면 더 끊어진 결과가 됨 | [원문] |
| Déguernel 외 2018([CMJ](https://api.crossref.org/works/10.1162%2FCOMJ_A_00460)), [Smailis 2019](https://pergamos.lib.uoa.gr/uoa/dl/object/2904486/file.pdf)가 인용 | 팩터 오라클 + 확률 모델, Parker Omnibook | 베이시스트 Louis Bourhis: 파커를 **조각보처럼 이은 것**, "음 다음 음, 프레이즈 다음 프레이즈로 들린다. 프레이즈 안에서도 화성적 의미가 꼭 있지는 않다" | [2차] |
| [Smailis 2019](https://pergamos.lib.uoa.gr/uoa/dl/object/2904486/file.pdf) | ImproteK 시연 영상 | "음악적이지 않은 점프"가 들리고 긴장·해결 윤곽이 자주 무너진다고 평가(재즈 연주자 관점의 학부 논문) | [원문] |
| [Pachet 2012](https://www.francoispachet.fr/wp-content/uploads/2021/01/pachet12b.pdf) | Continuator, OMax 계열 | 만든 사람 본인이 "비밥 제약 아래에서는 **설득력 있는 결과를 얻지 못했다**"고 씀. 자유 즉흥에서 가장 잘 된다고 함 | [원문] |
| [TU Delft MILES 논문](https://repository.tudelft.nl/record/uuid:822728ff-9769-429f-9a88-0f2e960a26e4) | 실제 솔로 통째 재생 / 토큰 팩터 오라클 / 토큰 마르코프 비교 | **실제 솔로를 그대로 가져온 쪽을 학생들이 평균적으로 가장 즐거워함.** 전문가도 사전 단계에서 "음악 출력의 질" 때문에 크게 선호. 학생 5명·전문가 3명뿐이고, 본 평가의 전문가 점수는 셋 다 낮고 차이가 작음. 토큰화가 음을 거칠게 바꾸므로 재조합만의 효과로 분리되지 않음 | [원문] |

### 유리한 근거

| 출처 | 내용 | 한계 | 수준 |
|---|---|---|---|
| [Nika & Chemillier, ICMC 2012](https://ehess.modelisationsavoirs.fr/marc/publi/Nika-Chemillier-ICMC2012_Proceedings.pdf) | 팩터 오라클이 "구조상 연속성"을 준다고 주장 | 설계 주장. 청취 비교 아님 | [요약] |
| [Pachet 2012, Virtuoso](https://www.francoispachet.fr/wp-content/uploads/2021/01/pachet12b.pdf) | 비밥 전용으로 다시 설계. 이음이 "저자에게는 들리지 않는다", "사람이 조종했을 때 프로 수준" | 저자와 함께 연주한 피아니스트의 주관 평가. 블라인드 아님 | [원문] |
| [Gillick·Tang·Keller, CMJ 2010](http://ai.stanford.edu/~kdtang/papers/cmj10-jazzgrammar.pdf) | 학습한 문법으로 만든 솔로가 누구 스타일인지 20명 중 95%(Clifford Brown), 90%(Miles Davis), 85%(Freddie Hubbard)가 맞힘 | **스타일 구별** 시험이지 좋은 솔로인지 시험이 아님. "아주 좋은 12~16마디 솔로"는 **약 25%**(저자 판단) | [원문] |

### 읽어 낸 것
- 여러 자료가 가리키는 방향은 같습니다. **끊지 않은 실제 연주가 길수록 좋게 들립니다.** 단위를 잘게 쪼개면 이음 자국은 줄 수 있지만 프레이즈의 방향이 없어집니다 [추정].
- Virtuoso가 다른 시스템과 달랐던 점은 세 가지입니다 [원문].
  - 재료를 크게 모으지 않고 **코드 종류마다 약 6개 프레이즈만 골라** 넣음
  - 문맥은 최대 2음만 봄. 더 늘려도 질이 좋아지지 않았다고 함
  - 방향(박마다 목표 음높이)은 **사람이 실시간으로 조종**
- 첫 번째 점은 사용자가 고른 릭 8개를 재료로 쓰는 것과 잘 맞습니다. 다만 Virtuoso는 박마다 같은 길이의 음을 채우므로, ReaLchords에서 나온 "8분음표만 이어짐" 불만이 다시 나올 위험이 있습니다 [추정].

---

## 3. Barry Harris 방식과 규칙 엔진

### 공개 구현

| 저장소 | 내용 | 라이선스·갱신 | 판단 |
|---|---|---|---|
| **[two-five-one-trio](https://github.com/ChrisUnityArto/two-five-one-trio)** ([바로 실행](https://chrisunityarto.github.io/two-five-one-trio/)) | 브라우저 재즈 트리오. 오른손에 "Barry Harris lines", "Bird lines", "Coltrane sheets"가 있고 왼손에 6th-diminished 보이싱이 있음. 코드를 직접 읽음 | **라이선스 없음**(코드를 가져다 쓸 수 없음). 2026-10-18 | 찾은 것 중 유일하게 실제로 Harris 식 라인을 만듦. MIDI 입출력 코드는 찾지 못함 |
| [Impro-Visor](https://github.com/Impro-Visor/Impro-Visor) | Barry Harris 문법은 없음. 연습 악보 2개와 스윙 예시 1개만 있음 | GPL-2.0 | Bud Powell, Tommy Flanagan, Kenny Barron, Cedar Walton, Red Garland **문법은 있음** |
| [barry-book](https://github.com/KyleDickersonComposer/barry-book) | 교재(악보). 생성기 아님 | MIT, 2026-06 | 규칙 참고용 |
| [bebop_lines](https://github.com/TYLERSFOSTER/bebop_lines) | 12음 기법식 순열로 반음계 라인 생성, MIDI 출력 | 라이선스 없음, 2025-05 | Harris 방식과 무관 |
| [Bebop_Generator](https://github.com/fugitiveinkc/Bebop_Generator) | David Baker 교재 기반을 목표로 함 | 없음, 2015 | 방치 |

### two-five-one-trio가 쓰는 규칙 [원문: 코드]
- 다음 코드음이 약박에 떨어질 차례면 반음을 하나 끼워 강박에 오게 함(반음 추가 규칙의 일반화)
- 3-5-7-9 피벗으로 올라갔다가 음계로 내려옴
- 다음 코드의 3음·7음을 위아래에서 감싸는 인클로저
- 셋잇단 아르페지오, 단3도 사이 반음 셋잇단, 16분음 턴
- 프레이즈는 코드음으로 끝나고 뒤에 쉼이 들어감
- 어떤 장치를 쓸지는 **대부분 고정 확률의 난수**로 고름. 프레이즈 전체 계획이나 모티프 발전은 없음

### 청취 평가
- **Barry Harris 규칙만으로 만든 라인의 청취 평가는 찾지 못했습니다.** Hal Galper의 forward motion을 알고리즘으로 옮긴 연구도 찾지 못했습니다.
- 가장 가까운 자료는 [Frieler & Zaddach 2022](https://reference-global.com/article/10.5334/tismir.87)입니다. 계층 마르코프로 구조를 정하고 음은 코드-스케일 이론으로 고릅니다. 재즈 전문가의 컴퓨터 솔로 식별 정확도 64.4%, 비전문가 41.7%, 오차 범위가 큼. 음색·아티큘레이션·미세 타이밍이 음 내용만큼 또는 그 이상 중요하다고 결론 [원문: 논문 페이지 초록]
- [Keating & Casey](https://arxiv.org/abs/2510.19666)의 코드톤 그래프는 기타 학생용 코드톤 연습 도구입니다. 비밥 경과음을 다루는지 확인하지 못했고 청취 평가도 못 찾았습니다. MIT, 저장소 2025-12 [요약 + 저장소 원문]

### 우리 이전 실패와의 차이
- 이전 규칙 실현(`PHRASE_REALIZER.md`)은 윤곽을 유지한 채 음을 코드음·음계음으로 바꾸는 방식이었고 "릭이 없다"는 평가를 받았습니다(평가는 `MODEL_SELECTION_RESEARCH.md` 기록). 인클로저·피벗·반음 추가 같은 **어휘 장치는 접근음 하나뿐**이었습니다.
- 어휘 장치를 넣은 엔진은 아직 사용자가 들어 본 적이 없습니다. 위 사이트로 바로 확인됩니다.
- 기대는 낮게 잡아야 합니다. 사용자가 좋아한 것은 Barry Harris의 **실제 연주**(4개 중 4개)이지, 그의 규칙으로 만든 라인이 아닙니다.

### 반음 추가 규칙 자체
교재 요약끼리 세부가 다릅니다. 한 워크시트는 시작 음에 따라 0·1·2·3개를 넣는다고 정리하고, 포럼에는 다른 설명도 있습니다 [요약] ([워크시트](https://studylib.es/doc/9332252/barry-harris-half-step-rules-for-dominant-chords), [포럼](https://www.jazzguitar.be/forum/improvisation/101660-david-baker-bebop-scales-barry-harris-half-steps-13.html), [Galliano 노트](https://irfu.cea.fr/Pisp/frederic.galliano/Zique/barry_harris.html)). 구현한다면 1차 자료(워크숍 영상·교재)로 다시 확인해야 합니다.

---

## 4. 시스템별 정리

"지연"은 공식 자료에 적힌 값만 썼습니다. 이 맥에서 잰 것은 없습니다.

| 시스템 | 공개·라이선스 | 맥 실행과 비용 | MIDI | 실시간 | 내 연주로 교체 | 마지막 갱신 |
|---|---|---|---|---|---|---|
| **[Somax2](https://github.com/DYCI2/Somax2)** | 공개, GPL-3.0 | macOS 유니버설 dmg 269MB. Max 8.6+ 또는 9.0.3+ 필요 | 입출력 모두 | 됨. 지연 수치 못 찾음 | 됨. MIDI 파일 여러 개로 말뭉치 제작, 선율·화성 채널 지정 | v2.7.0 2025-03-25. 저장소 push 2026-11-25 |
| Somax for Live | [공지 2026-03-18](https://discussion.forum.ircam.fr/t/new-release-somax-for-live/174234) | Ableton Live + Max for Live 필요. Live 12 Standard 이상이라는 표기 있음 [요약] | 확인 못 함 | 됨 | [추정] 됨 | 2026-03 |
| **[Djazz](https://github.com/DYCI2/Djazz)** | 공개, README에 GPLv3 | Max 8.5+. 2.0은 Rosetta, 2.1은 ARM. zip 34.5MB | MIDI 패치 있음(파일 목록) | 됨 | 됨 | v2.0 2025-05-07, push 2026-03-23 |
| [Dicy2](https://github.com/DYCI2/Dicy2) | 공개, GPL-3.0 | Max 8+ 와 MuBu. dmg 572MB | 문서에서 확인 못 함 | 됨 | 됨 | 릴리스 2022-12, push 2025-05 |
| ImproteK / OMax | 연구용. Djazz·Dicy2·Somax2가 이어받음 | 위 후속판 사용 | — | — | — | — |
| **[Continuator 2.0](https://github.com/fpachet/continuator)** + [vo-regular-bp](https://github.com/fpachet/vo-regular-bp) | 공개, **MIT** | Python 3.11+, 무료. 약 38MB | 입출력 모두(mido) | 아래 참고 | 됨. MIDI 파일·폴더 학습, 12조 이조 지원 | 2026-10-20 / 2026-12-14 |
| [Impro-Visor](https://github.com/Impro-Visor/Impro-Visor) | 공개, GPL-2.0 | Java 1.8, 무료. 저장소 약 532MB | 있음 | 주고받기 기능 있음 [기존 조사] | 됨. 악보(코드+선율)에서 문법 학습 | 커밋 2019-06, push 2023-12 |
| [Band-in-a-Box 2026 Mac](https://www.pgmusic.com/bbmac.packages.htm) | 상용, 비공개 | Pro $129(MIDI Soloist 150+), MegaPAK $269, UltraPAK $469 | MIDI Soloist 포함. 내보내기는 페이지에 언급 없음 | 연주를 듣고 반응하는 기능은 확인 못 함 | 확인 못 함 | 2026-04 |
| GenJam | 내려받을 곳을 못 찾음 | — | 트럼펫 연주를 듣고 주고받음 [요약] | 됨 | 듣고 고르는 진화 방식 | — |
| [SmartLooper](https://neurips.cc/virtual/2025/123765) | 코드 못 찾음. "초기 시제품" 영상 2개 | — | 확인 못 함 | 됨 | 됨. 본인 연주 조각을 확산 모델 임베딩 거리로 이음 | 2025 |
| Virtuoso (Pachet) | 프로그램 공개본 못 찾음. 방법은 논문에 있음 | — | 있음 | 됨 | 됨 | 2011~12 |
| Virtual Band / Reflexive Loopers | 검색에서 근거를 찾지 못함 | — | — | — | — | — |

### 비용 메모
- **Max 가격**: 영구 $438.90, 연 $132, 월 $14.29 [원문: [공식](https://cycling74.com/shop/max)]
- **결제 없이도 시험 가능**: 30일이 지나도 실행·편집은 되고 저장만 막힌다고 합니다 [요약: [공식 도움말](https://support.cycling74.com/hc/en-us/articles/360049930694-Do-I-have-to-purchase-Max-to-open-and-use-a-patcher), 직접 열면 403이라 발췌만 확인]

### Continuator 2.0 속도 [원문: 저장소 docs/todo.md, 제작자 측정, macOS ARM64]

| 조건 | 처음 | 반복 |
|---|---|---|
| 549음 말뭉치, 64음 생성, 마지막 음 지정 | 44 ms | 0.63 ms |
| 같은 조건 + 12조 이조 | 468~712 ms | 1 ms 미만 |
| 8,192음 말뭉치 첫 생성(모델 구성 포함) | 약 288 ms | 약 1.2 ms |

- 첫 계산은 연주 전에 끝내 둘 수 있으므로, Aria에서 겪은 마감 초과 문제는 생기지 않을 가능성이 큽니다 [추정].
- 기본 화면은 "내가 한 프레이즈를 치고 1초 쉬면 이어서 답하는" 주고받기입니다. **왼손과 동시에 오른손을 치는 기능은 직접 짜야 합니다.**
- 이 라이브러리의 음악 청취 평가는 찾지 못했습니다. 논문 초록에도 없습니다 ([arXiv 2605.07839](https://arxiv.org/abs/2605.07839), 저장소에 NeurIPS 2026 채택으로 표기).

---

## 5. 추천: 시험 순서

### 시험 A. 10분, 설치 없음: 규칙 라인 들어 보기
- [two-five-one-trio](https://chrisunityarto.github.io/two-five-one-trio/)에서 오른손을 "Barry Harris lines"로, 스윙 슬라이더를 최솟값 50(균등)으로 둡니다. 코드에서 범위 50~75를 확인했습니다.
- 질문 하나: "이 라인 중에 다시 쓰고 싶은 게 있는가"
- 없으면 규칙 엔진은 여기서 끝냅니다. 직접 만들지 않습니다.
- 음색은 브라우저 합성음이라 실제 피아노보다 불리합니다.

### 시험 B. 하루, 다운로드 없음: 얼마나 자주 이어도 괜찮은가 ← 가장 먼저 권함
이음 방식의 문제인지, 재조합 자체의 문제인지를 가르는 시험입니다. 읽은 문헌에는 이 답이 없습니다.

- 재료: 이미 가진 Barry Harris MIDI에서 코드 진행을 확인할 수 있는 한두 곡. 왼손은 **원래 연주의 왼손**을 씁니다(#1846에서 정한 조건).
- 비교 4가지, 같은 8마디:
  1. 원래 오른손 그대로(이음 0회)
  2. 약 4마디마다 한 번 건너뜀. 직전 3~4음과 박 위치가 같은 곳으로만
  3. 약 1마디마다 한 번 건너뜀. 조건은 같음
  4. 기존 #1846 방식
- 판정(듣기 전에 고정):
  - 1이 싫으면 재료나 피아노 소리 문제이므로 이 계열 전체 중단
  - 1만 좋으면 재조합 중단. 긴 원본 프레이즈를 쉼과 함께 쓰는 방식만 남김
  - 2까지 좋으면 Continuator 2.0(MIT) 위에 실시간판을 만들 근거가 생김
- 걸림돌: 이 MIDI에는 박 정보가 없습니다. 고른 구간의 박을 손으로 찍어야 합니다. 겹치는 자리가 충분히 있는지도 해 봐야 압니다.

### 시험 C. 하루, 받을 것 있음: Somax2
- 받을 것: Max(무료 시험, 크기 미확인) + Somax2 dmg 269MB(GPL-3.0). **사용자 승인 필요**
- 방법: Barry Harris와 Tigran MIDI로 말뭉치를 만들고, 왼손을 화성 영향으로 연결, `Continuity`를 1보다 높게, MIDI 출력을 FL Studio로 보냄
- 장점: 실시간 루프, 말뭉치 교체, MIDI 입출력이 이미 됨. 신경망 추론이 없음
- 약점: 코드 진행을 지키는 비밥 라인용이 아님. 2절의 불만이 그대로 나올 수 있음. Tigran 쪽 질감에 더 맞을 가능성이 있음 [추정]

---

## 6. 버릴 것

| 대상 | 이유 |
|---|---|
| 릭 단위 이어 붙이기 반복 | 이미 중단 결정. 문맥·박·템포를 맞추지 않은 같은 구조로는 얻을 정보가 없음 |
| 규칙 엔진 새로 개발 | 시험 A를 통과하기 전에는 근거가 없음 |
| Impro-Visor를 본선으로 | 저자 기준으로도 좋은 솔로가 약 25%. 음을 규칙으로 다시 골라 연주자의 실제 음이 남지 않음. Bud Powell 문법 출력을 몇 개 들어 보는 정도만 가치 있음 |
| Keating & Casey 그래프 | 코드톤 연습용. 라인의 재료로 부족 |
| Band-in-a-Box | 유료이고 사용자 연주에 반응하는지 확인 못 함 |
| GenJam, SmartLooper, Virtuoso 프로그램 | 받아 쓸 수 있는 공개본을 못 찾음 |
| Dicy2 | 왼손 반응형 MIDI 솔로 용도로는 Djazz·Somax2보다 나은 점을 못 찾음 |

---

## 7. 확신이 낮은 부분과 확인하지 못한 것

- 박 위치와 템포를 맞추면 "기계적" 느낌이 줄어드는지는 **추정**입니다. 측정한 자료가 없습니다.
- Bourhis의 말은 Smailis 논문이 인용한 것입니다. Déguernel 원문은 열지 못했습니다.
- ImproteK 2017 논문과 Somax2 HAL 페이지는 접근 차단으로 읽지 못했습니다. Somax2의 청취 평가 논문도 찾지 못했습니다.
- Lubat의 "연결이 없다"는 스윙 느낌에 대한 말이기도 합니다. 이 사용자는 스윙을 싫어하므로 그대로 옮겨 적용하기 어렵습니다.
- TU Delft 비교는 참가자가 매우 적습니다.
- Somax2의 실제 지연, 무료 상태의 Max에서 끝까지 되는지는 써 봐야 압니다.
- two-five-one-trio는 코드만 읽었고 소리를 듣지 않았습니다. 품질 판단은 없습니다.
