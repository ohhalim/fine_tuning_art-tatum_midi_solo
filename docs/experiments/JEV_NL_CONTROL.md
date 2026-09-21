# Jev 자연어 연주지시 라우터 — 조사와 로컬 실험

작성 2026-09-21. 브랜치 `exp/jev-nl-control` (로컬 전용, push 안 함).
**실호출 0회.** 아래 모델 성능 수치는 없다. 있는 것은 규칙 baseline 실측뿐이다.

## 1. 공식 문서 확인 (업체 주장, 독립 벤치마크 아님)

| 항목 | 값 | 출처 |
|---|---|---|
| 모델 | `jev-1.13.0` (`jev-latest`/`jev-preview`), 유일 모델 | models.md |
| 가격 | 입력 $42/10억 토큰, **출력 무료** | models.md |
| 한도 | 250k tok/s, 1,200 req/min ("동적 조정 중") | models.md |
| 컨텍스트 | 64k/요청, state + 최장 질문 32k | models.md |
| 입력 | **텍스트 전용. 이미지·오디오·비디오 불가** | models.md |
| SDK | Python `typesafe-sdk`, JavaScript | llms.txt |
| 인증 | `TYPESAFE_API_KEY`, `POST https://api.typesafe.ai/v1/systemone` | quickstart |
| 언어 | 영어가 주 학습 언어. **비영어는 사전 테스트 권고** | models.md |

프리미티브: `Choice`(라벨 선택 + 확률분포 + confidence), `Score`(루브릭 점수),
`Noul`(0~1 참값). confidence 는 분포 집중도에서 유도되며 0~1.
문서 권고는 `<0.5` 보류, 고위험은 `>0.9`.

### 문서가 스스로 밝힌 약점 (jev-1.13 jaggedness)

- "not a calculator", 수학·논리 약함
- 카운팅 불안정, "error grows with the size"
- **"두 값이 서로 가까운지 신뢰성 있게 판단하지 못함"**
- 지시를 매우 literal 하게 읽음 ("답을 원한 질문이 아니라 쓴 질문에 답한다")
- 무관한 state 가 커지면 정확도 하락
- 이중부정·간접 지시 약함

**음악·오디오·MIDI 언급은 문서 어디에도 없다.** 텍스트 전용이므로
연주 자체를 들을 수 없다. 음악 품질 판정에는 쓸 수 없다.

## 2. 설계 판단

위 약점이 설계를 결정했다.

**`Score`로 숫자를 받지 않는다.** 숫자·근접 비교가 문서화된 약점이다.
마침 기존 코드의 노브가 전부 닫힌 라벨 집합이라 `Choice`에 정확히 맞는다.

```
VALID_DENSITIES = {sparse, medium, dense}
VALID_ENERGIES  = {low, mid, high}
VALID_SECTIONS  = {intro, build, breakdown, drop}
```

**질문마다 `unchanged` 선택지를 넣는다.** 모델이 "쓴 질문에 답한다"고
문서화돼 있으므로, 이게 없으면 "더 크게"가 density 까지 억지로 바꾼다.

**state 에 지시문과 현재 설정만 넣는다.** 일상 지시는 상대적이라
("더 성기게" = 지금보다) 현재값이 필요하고, 그 외에는 아무것도 안 넣는다.
무관한 state 가 정확도를 떨어뜨린다는 문서 경고와, 연주 데이터를 외부로
보내지 않는다는 원칙이 같은 방향이다. 코드 진행·seed 는 payload 에 없다
(테스트로 고정).

**경계**
- 오프라인 전용. MIDI 콜백·스케줄러 스레드에서 호출 금지
- 음악 품질 자동평가 아님, note safety 검증 대체 아님
- `validate_generated_token_block` / `build_scheduled_midi_block` 가 재생
  가능성의 유일한 권위로 남는다

**보류 조건** (하나라도 걸리면 그 노브는 그대로 둔다)
confidence 하한 미달(기본 0.60) · `unchanged` · 스키마 밖 라벨 ·
현재값과 동일 · 답이 malformed · 전송 실패. 결과 request 는 항상
`validate()` 를 통과한다.

## 3. 실측 — 규칙 baseline (모델 아님)

합성 지시문 19건. 실제 연주 파일은 쓰지 않았다.

| | 정답 | 오답 | 보류해버림 |
|---|---|---|---|
| 규칙 baseline | **13/19 (68%)** | **0** | 6 |

놓친 6건은 전부 **방향 키워드가 없는 의역**이다:
"숨 쉴 틈을 좀 줘", "여백을 더 살려", "좀 밀어붙여", "한 발 물러서서",
"너무 정신없어", "힘을 좀 빼고".

보류해야 하는 4건(모순·스타일 지시·무관·라우팅 안 하는 노브)은 전부 맞게 보류했다.

## 4. 가치 판단

**규칙 baseline 이 오답 0 으로 68% 를 이미 처리한다.** 따라서 Jev 의 가치는
"정확도를 올리는가"가 아니라 **"남은 6건의 의역을 오답 없이 바꿔주는가"** 하나로
좁혀진다. 이건 실호출로만 답할 수 있다.

미리 잡히는 위험 두 가지:
1. **한국어.** 문서가 영어를 주 학습 언어로 명시하고 비영어 사전 테스트를
   권고한다. 위 의역은 전부 한국어 관용구다.
2. **상대 지시의 간접성.** "현재 dense → 숨 쉴 틈 → medium" 은 한 단계
   indirection 이고, 문서가 indirection 약점을 명시한다.

둘 다 실호출 전에는 판정할 수 없다. 비용은 무시할 수준이다
(요청당 수백 토큰 × $0.042/M).

## 5. 실호출에 필요한 것 (승인 대기)

1. typesafe.ai 계정과 API 키 발급 — **계정 생성은 승인 필요**
2. `TYPESAFE_API_KEY` 환경변수 설정 (현재 미설정 확인함, 값은 출력하지 않음)
3. 유료 호출 승인 — 19건 × 2질문, 요청당 수백 토큰 수준

승인되면:
```
TYPESAFE_API_KEY=... python scripts/compare_nl_control_router.py --live
```
`jev` 열이 붙고 정답/오답/보류가 baseline 과 나란히 찍힌다.
호출 전까지 그 열은 비워 둔다 — **mock 은 측정이 아니다.**

## 6. 파일

| 파일 | 내용 |
|---|---|
| `inference/control/nl_router.py` | payload 생성 · 응답 해석 · 보류 규칙 |
| `inference/control/rule_baseline.py` | 키워드 baseline |
| `scripts/compare_nl_control_router.py` | 비교 (`--show-payload`, `--live`) |
| `tests/test_nl_control_router.py` | 21건 |

의존성 추가 없음. 어댑터가 평범한 dict 로 말하므로 SDK 없이도 전부 검증된다.
`--live` 만 표준 라이브러리 `urllib` 을 쓴다.
