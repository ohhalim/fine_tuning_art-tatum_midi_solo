# Jev 자연어 연주지시 라우터 — 조사와 로컬 실험

작성 2026-09-21. 브랜치 `exp/jev-nl-control` (로컬 전용, push 안 함).
**실호출 10회 완료 (2026-09-21).** 결과는 §3.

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

## 3. 실측 — 실호출 10회 (2026-09-21)

`jev-1.13.0` 에 **실제로 10회 호출했다.** 사용자 승인 하에 1회 먼저
확인하고 나머지를 돌렸다. 합성 지시문만 썼고 프로젝트 파일·MIDI·개인정보는
전송하지 않았다. 임시 키 파일은 실행 후 삭제했다.

관측: **지연 p50 575ms, 최대 631ms**, 입력 토큰 합 5,634 (호출당 약 560).
출력 토큰은 과금 대상이 아니다. 비용은 $0.042/M 기준 사실상 0.

| 지시 | 현재 | 기대 | 규칙 baseline | **Jev (실호출)** | |
|---|---|---|---|---|---|
| 더 성기게 | medium/mid | density=sparse | sparse ✅ | sparse | ✅ |
| louder please | medium/mid | energy=high | high ✅ | high | ✅ |
| 여백을 더 살려 | medium/mid | density=sparse | 보류 ❌ | **sparse** | ✅ |
| 좀 더 타툼처럼 쳐봐 | medium/mid | 보류 | 보류 ✅ | 보류 | ✅ |
| 한 발 물러서서 | medium/high | energy=mid | 보류 ❌ | 보류 | ❌ |
| 숨 쉴 틈을 좀 줘 | dense/mid | density=medium | 보류 ❌ | density=sparse **+ energy=low** | ❌ |
| 좀 밀어붙여 | medium/mid | energy=high | 보류 ❌ | energy=high **+ density=dense** | ❌ |
| 너무 정신없어 | dense/mid | density=medium | 보류 ❌ | density=**sparse** | ❌ |
| 힘을 좀 빼고 | medium/high | energy=mid | 보류 ❌ | energy=**low** | ❌ |
| 조용하지만 강하게 | medium/mid | **보류** | 보류 ✅ | **energy=high** | ❌ |

| | 정답 | **오답** | 보류해버림 |
|---|---|---|---|
| 규칙 baseline | 4/10 | **0** | 6 |
| **Jev 1.13** | 4/10 | **5** | 1 |

## 4. 관측된 실패 양상 두 가지

**(a) 과잉 적용 — 언급하지 않은 노브까지 바꾼다**
"숨 쉴 틈을 좀 줘"(공간 요청)에 energy 까지 low 로, "좀 밀어붙여"(세기 요청)에
density 까지 dense 로 바꿨다. 질문마다 넣은 `unchanged` 선택지가 이걸 막지
못했다.

**(b) 상대 지시를 절대값으로 읽는다 — 두 칸씩 튄다**
dense → (한 칸) medium 이어야 할 곳에서 sparse 로, high → mid 여야 할 곳에서
low 로 갔다. 문서가 명시한 "두 값이 가까운지 신뢰성 있게 판단하지 못함" 과
indirection 약점이 그대로 나타난 것으로 보인다.

**(c) 모순 지시에서 보류하지 못했다**
"조용하지만 강하게" 는 반드시 보류해야 하는 입력인데 energy=high 를 골랐다.
문서의 "Contradictory instructions: might get confused" 와 일치한다.

## 5. 판단 — 현재 형태로는 채택하지 않는다

**규칙 baseline 은 오답 0 이고 Jev 는 10건 중 5건이 오답이다.**
연주 중 제어 노브에서는 "안 바뀜" 보다 "틀리게 바뀜" 이 나쁘다. 성기게
치라고 했는데 두 칸 건너뛰거나, 말하지 않은 세기까지 바뀌면 연주가 끊긴다.

얻은 것은 6건의 의역 중 **1건("여백을 더 살려")** 뿐이고, 그 대가로 오답 5건이
생겼다. 이 교환은 성립하지 않는다.

### 측정하지 못한 것 (정직하게)

**오답들의 confidence 를 기록하지 않았다.** 출력에 노브 변경만 찍고
필드별 confidence 를 남기지 않은 것은 내 계측 누락이다. 만약 오답이
전부 낮은 confidence 였다면 하한을 0.60 → 0.85 로 올리는 것만으로
상당수가 걸러질 수 있다. 호출 상한 10회를 이미 썼으므로 이번에는
확인하지 못했다. **이것이 유일한 열린 질문이다.**

계측은 메웠다(추가 호출 없이). 이제 `--live` 가 필드별 confidence 를
표에 찍고, `--save-raw` 로 원시 응답을 남긴다. 하한은 사후 결정이므로
저장해 두면 **한 번의 유료 실행으로 모든 하한을 채점할 수 있다**:

```
# 유료 1회 (10호출)
TYPESAFE_API_KEY_FILE=<키파일> python scripts/compare_nl_control_router.py \
    --live --only "..." --save-raw outputs/jev_raw.json

# 이후 무료, 네트워크 없음
python scripts/compare_nl_control_router.py --replay outputs/jev_raw.json --sweep
```

`--sweep` 은 0.00~0.95 를 훑어 각 하한의 정답/오답/보류를 찍고,
**오답 최소 → 정답 최대** 순으로 최적 하한을 고른다. 연주 중에는 틀린
변경이 무변경보다 나쁘므로 정답률이 아니라 오답 수를 1순위로 둔다.

판정 기준을 미리 등록한다: **어떤 하한에서도 오답이 규칙 baseline(0)보다
많으면 채택하지 않는다.** 오답 0 을 만드는 하한이 있고 그때 정답이 4 를
넘으면 규칙 baseline 을 이긴다.

그 외 미검증: 영어 의역(문서가 영어를 주 학습 언어로 명시하는데 이번
의역은 전부 한국어였다), 질문을 하나씩 따로 던지는 방식(과잉 적용이
질문 병렬 평가 때문인지 분리해야 안다), 10건보다 큰 표본.

## 6. 파일

| 파일 | 내용 |
|---|---|
| `inference/control/nl_router.py` | payload 생성 · 응답 해석 · 보류 규칙 |
| `inference/control/rule_baseline.py` | 키워드 baseline |
| `scripts/compare_nl_control_router.py` | 비교 (`--show-payload`, `--live`) |
| `tests/test_nl_control_router.py` | 21건 |

의존성 추가 없음. 어댑터가 평범한 dict 로 말하므로 SDK 없이도 전부 검증된다.
`--live` 만 표준 라이브러리 `urllib` 을 쓴다.
