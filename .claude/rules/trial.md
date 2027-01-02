---
paths:
  - "mllabs/_trial.py"
  - "mllabs/_trial_store.py"
  - "tests/test_trial.py"
---

### Trial (`_trial.py`)
평가할 구성 하나. **Experiment 클래스는 없음** — Trial 리스트를 직접 넘긴다.

- **`Trial`**: `name`, `processor`, `method`, `adapter`, `params`, `edges`, `desc`, `tag`, `pipeline_version`, `src_trial`, `grp`
  - `desc`: 순수 표시용 설명 문자열 — `PipelineBuilder`의 `desc`와 같은 역할(매칭/diff/저장 식별에 전혀 관여 안 함). 안 주면 `None`
  - **`pipeline_version`은 정의의 일부다** — 어느 Pipeline 버전에 대한 후보인지. `None`이면 미스탬프이고 `Project.set_trial`이 최신 published로 채운다. `TrialStore.has()`가 이걸 비교하고 `exp()`가 채택 버전과 대조한다("Trial/Predictor 버전 스탬프" 섹션)
  - `get_spec()`: 노드의 `Pipeline.get_node_spec()`과 **똑같은 `ProcessorSpec`** 반환 — `pipeline_version`은 안 들어간다. 실행 입력이 아니라 게이트라서 `desc`/`tag`와 같은 자리다
  - **이름이 식별자**. `TrialStore`(`trials` 테이블 PK)의 키이자 `experiment_hist`가 매다는 것이고, `exp()`가 참조하는 것도 이 이름 — Trial 객체는 프로젝트에 등록될 때만 등장하고 실행 경로엔 이름만 다닌다
  - 정의를 값으로 비교하는 별도 유틸(content_key 류)은 없다 — `TrialStore.has()`가 `get_spec()`과 버전을 직접 비교. 이 비교가 `Project.set_trial`의 문지기(변경 여부 + 성공 이력 있는 이름 동결)를 떠받침
  - **`src_trial`**: 이 Trial이 어디서 파생됐는지, 참고용 — `Predictor.src_trial`과 같은 정책(FK 없음, 검증 없음, staleness 없음. `has()`도 desc/tag처럼 비교 대상에서 제외). `chain()`이 채우는 것 외엔 아무도 안 건드린다
  - `node_names()`: edges가 참조하는 노드 이름 집합
  - **`chain(name, pipeline_version=None, **overrides)`** → `Trial`: 자신에서 파생된 새 Trial. `name`은 **필수**(같은 `TrialStore`에 들어가므로 `self.name` 재사용은 자기 자신의 행을 덮어씀). 지정 안 한 필드는 상속하되 `params`는 `self.params` 위에 partial merge, `edges`는 키별로 `_combine_edges`(그룹/노드 상속과 같은 `+`/`-` 관례)로 결합 — 완전 대체가 아님. override는 **존재 여부로 읽는다**(`adapter=None`은 명시적으로 지우는 것과 미지정 상속을 구분해야 해서 `**overrides`를 씀, 단순 키워드 기본값 `None`으로는 둘을 못 가른다). `pipeline_version`은 `None`(기본, unstamped — `Project.set_trial`이 최신 published로 채움) / `-1`(`self.pipeline_version` 상속) / 그 외 정수(그대로 사용). `src_trial=self.name` 자동 세팅
  - **자동 이름은 여기서 안 만든다** — `Trial`은 store 참조가 없는 순수 데이터라 "전역에서 유일한 다음 번호"를 스스로 답할 수 없다. 그건 `TrialStore.next_name`이 맡고, `Project.chain_trial`이 이름 채우기 + `chain()` + 등록을 한 호출로 묶는다

- **`TrialGroup`**: Trial을 만들 때 쓰는 틀 — `name`/`parent`/`processor`/`method`/`adapter`/`params`/`edges`/`desc`. 저장은 `TrialStore.trial_grps`, 저작은 `Project.set_trial_grp`(전체 교체)
  - **`grp`를 준 새 Trial은 `Project.set_trials`에서 그룹 값을 물려받아 자기 값으로 저장한다** — Trial 쪽이 우선, `params`/`edges`는 키별(`_combine_edges`). 물려받는 건 그때 한 번이고(`Trial._inherits`), store에서 나온 Trial은 다시 안 물려받는다. 그래서 그룹은 언제든 바꿀 수 있고 기존 Trial은 그대로다. 아직 안 물려받은 Trial은 `chain()`/`trials.register()`가 거부
  - 그 뒤 `grp`는 이름표일 뿐이다 — `has()` 비교에 안 들어가고, `add_to_trial_grp`/`remove_from_trial_grp`가 끝난 Trial도 값 그대로 넣고 뺀다. `grp` 없이 다시 등록하면 소속을 유지한다. `chain()`은 소속을 안 물려받는다(`grp=`로 지정)
  - 그룹과 Trial은 이름을 공유하지 않는다 — `StackingAnalyzer.score`에서 그룹 이름이 직접 속한 Trial들의 평균을 뜻해서. Trial이나 자식 그룹이 남은 그룹은 `remove_trial_grp`가 거부

- **`GridTrials(processor, edges, method, adapter, params, param_grid, tags, grp)`** — `Project.make_trials`용 생성기. `combos() -> list[dict]`가 전부(각 dict는 `processor`/`edges`/`method`/`adapter`/`params`/`tag` — `Trial(name=..., **combo)`의 `name` 뺀 나머지)
  - **이름을 전혀 안 만든다** — 예전 자유함수 `make_trials`가 `{name}_{idx}`를 combo 개수 기반 zero-pad로 파생시켰던 게 결함이었다(#132): 1개→2개면 원래 이름이 사라지고, 10개→11개면 자릿수가 늘어 **전부** 밀리고, grid 값이 하나 늘면 같은 idx가 다른 조합을 가리키게 됐다. `GridTrials`는 애초에 이름 개념이 없어서 이 결함이 구조적으로 불가능하다 — 이름은 순전히 `Project.make_trials` 쪽(`TrialStore.next_name`) 책임
  - `params`(전 combo 공통) + `param_grid`(`{param: [values]}`) 카테시안 곱, grid 키 정렬 기준 결정적 순서
  - `_validate_processor`/`_validate_adapter`/`_validate_params`로 생성자에서 spec 검증 (Pipeline과 동일 규칙)
  - **`GridTrials` 하나만이 아니다** — `combos() -> list[dict]`만 지키면 다른 생성기도 같은 자리에 낄 수 있다. `_validate_edges(edges, where)`(`_trial.py`)로 edges 구조 검증을 뽑아둬서 `GridTrials`/`ListTrials`가 같은 검증을 공유

- **`ListTrials(combos, processor=None, edges=None, method='predict', adapter=None, params=None, tag=None)`** — `GridTrials`가 못 하는 자리(모델 계열 bake-off처럼 combo마다 `processor` 자체가 다른 경우)를 위한 생성기. *combos*는 `Trial` 생성자 kwargs를 `name` 뺀 채로 손으로 나열한 리스트(`processor`/`edges`/`method`/`adapter`/`params`/`tag`/`desc`) — 아무것도 필수가 아니고, 생성자의 `processor`/`edges`/`method`/`adapter`/`params`/`tag`가 각 엔트리의 공통 기본값이 된다
  - **`processor`/`method`/`adapter`/`tag`/`desc`는 통째로 override** — 엔트리가 지정하면 공통값을 완전히 대체. `desc`만 공통 기본값이 없다(손으로 쓰는 리스트라 조합마다 설명을 다는 게 자연스러워서)
  - **`params`/`edges`는 키 단위로 병합** — `{**공통, **엔트리}`, 공통에 있고 엔트리에 없는 키는 남고, 둘 다 있으면 엔트리가 이긴다. `Trial.chain`의 `_combine_edges`(DSL 문자열 `+`/`-` 상속)와는 다른, 더 단순한 dict-level override
  - `processor`는 최소 하나(공통 또는 엔트리)는 있어야 함 — 최종 병합된 값마다 `GridTrials`와 동일하게 `_validate_processor`/`_validate_adapter`/`_validate_params`/`_validate_edges`로 생성자에서 검증
  - 이름은 여기서도 안 만든다 — `GridTrials`와 같은 이유로 `Project.make_trials`(`TrialStore.next_name`) 책임

### TrialStore (`_trial_store.py`)
```sql
trials(name PK, desc, processor, method, adapter, params, edges, tag,
       pipeline_version, src_trial, grp)
trial_grps(name PK, parent, processor, method, adapter, params, edges, desc)
experiment_hist(trial_name, experimenter, outer_idx, inner_idx,  -- PK
                pipeline_version, data_version, status, recorded_at, info,
                reproducible)
trial_seq(id)  -- 오토인크리먼트뿐, next_name()의 전역 카운터
```
- **`pipeline_version`이 양쪽에 다 있는데 뜻이 다르다** — `trials`의 것은 *요구* 버전(정의의 일부, 게이트가 대조하는 값), `experiment_hist`의 것은 *실제로 돈* 버전. 게이트가 있어서 새로 쓰이는 행은 항상 둘이 같지만, 게이트 이전에 기록된 행은 아니고 `get_hist(pipeline_version=)`과 `error_trials()` 반환 dict가 이 컬럼을 쓴다 — 중복이라 지우기엔 비용이 더 크다
- **인조식별자도 content hash도 없다.** 두 테이블 다 **이름이 PK**(`trials`는 trial 이름, 이력은 trial 이름 + experimenter 이름). `pipeline_version`은 해시가 아니라 **정수**로, 그 실행의 `Experimenter.pipeline_version`을 그대로 기록
- 이름으로 키잉하는 이유: Experimenter가 이미 이름으로 키잉돼 있어(`{project}/exp/{name}`) 조인 없이 읽히고, **이름을 재정의하면 행을 덮어쓴다**가 두 테이블 모두 일관됨(`register`는 `INSERT OR REPLACE`)
- 정의 일치 여부는 값 비교 하나로 충분해서(`has()`) 해시 컬럼을 두지 않는다. `experiment_hist`는 실행 로그일 뿐 정의의 출처가 아니므로, 이름이 재정의되면 예전 정의를 복원하는 기능은 없다
- **재실행 여부는 `experiment_hist`가 판정한다** — `Experimenter._make_jobs`는 `experiment_hist`의 fold별 `status`만 본다: `'built'`면 스킵, `'error'`거나 기록이 없으면 job 생성. **디스크에 이와 어긋날 것이 애초에 없어서**(Trial은 아티팩트를 안 남김) 이게 유일하게 가능한 판정이고, 다시 돌리려면 `e.remove_trial_result(name)` 하나면 된다. 재정의해도 이미 `'built'`인 fold는 자동 재실행되지 않으며, **애초에 그런 재정의가 `Project.set_trial`에서 막힌다**
- `register(trial)`/`register_all(trials)`: 이름 기준 upsert — **문지기가 없는 저수준 API**. 성공 이력 검사를 거치는 저작 진입점은 `Project.set_trial`/`set_trials`
- `has(trial)`: 그 이름에 저장된 게 **지금** 이 정의와 같은지 `get_spec()`과 버전으로 비교. 저장된 게 아예 없으면 `False`(호출부가 부재를 따로 안 봐도 되게). `desc`/`tag`/`src_trial`은 비교 대상이 아님 — 표시·provenance용이라 실행이 달라지지 않음. **`pipeline_version`은 비교 대상**이다 — 어디서 돌 수 있는지를 가르므로, 같은 필드라도 다른 버전이면 다른 정의다. 파이프라인이 바뀐 뒤 같은 이름을 다시 등록하면 이게 "변경"으로 잡혀서 `set_trial`의 동결에 걸린다
- `get_by_name(name)`/`list_trials(name=, processor=, method=, pipeline_version=, src_trial=, tag=, desc=)`: **`Trial` 객체**를 반환(`PredictorStore`와 같음). `exp()`가 이름으로 받아 여기서 정의를 꺼내 실행하므로, 넣은 것과 같은 것이 나와야 함
  - `list_trials`의 필터는 전부 SQL `WHERE`(AND 결합, `None`이면 스킵) — `get_hist`/`remove_hist`와 같은 동적 WHERE 모양. `name`/`processor`/`method`/`pipeline_version`/`src_trial`은 정확 일치, `desc`는 `LIKE '%...%'`(자유 서술문이라 부분일치), `tag`는 SQLite JSON1의 `json_each`로 **리스트 소속 여부**를 봄 — `tag` 컬럼은 JSON 배열 TEXT라, 저장된 문자열에 직접 부분일치를 걸면 `'b'`가 `'ab'`의 JSON 인코딩 안에서 잘못 걸릴 수 있어 그렇게 안 함. Pipeline 쪽 `get_node_names(query)`(None/list/정규식) 관례와는 **의도적으로 다르다** — 여긴 SQL 컬럼 값 매칭이 자연스러운 자리라서
- `remove(name)`: **정의만** 삭제 — `experiment_hist`는 그대로 두어 "정의가 사라진 뒤에도 무엇이 돌았는지는 읽힌다". 프로젝트에서 통째로 걷어내는 건 여러 store에 걸친 일이라 `Project.remove_trial(name)`
- `record(trial_name, experimenter, outer_idx, inner_idx, pipeline_version, status, recorded_at=, info=, data_version=)`, `get_hist(trial_name=, experimenter=, pipeline_version=, status=, data_version=)`, `get_status(...)`, `remove_hist(...)`
  - `recorded_at`은 이 행이 쓰인 시점(안 주면 `_common.utc_now()`, `NodeStore.node_hist`/`CollectHist.collect_date`와 같은 포맷) — `info['started_at']`(`_process()`가 실행을 시작한 시점)과는 다른 질문에 답한다
- **`next_seq()`**: `trial_seq`에 빈 행을 하나 insert하고 그 rowid를 반환하는, 영속되는 단순 증가 카운터 — `PipelineStore`의 `MAX(version)+1`과 같은 자리지만, 기존 행에서 유도하지 않고 자기만의 테이블로 둔다(Pipeline 버전과 달리 Trial 이름은 재사용되지 않아서 유도할 "기존 최댓값"이라는 개념 자체가 신뢰할 수 없음)
- **`next_name(name_or_prefix)`**: 이름 또는 prefix를 주면 앞쪽 비숫자 부분을 prefix로 뽑아 `next_seq()`와 이어붙인 `{prefix}{seq}`를 반환. 번호는 **전역**(전 prefix 공유)이고 그 prefix 아래 뭐가 등록돼 있는지는 안 본다 — "assign, never derive"(#132)를 그대로 구현한 것. 충돌 방지 로직은 없음 — 겹치면 `set_trial`의 freeze gate가 안전망

### Trial 재현 가능 상태
Trial은 기록이다 — 버전이 바뀌어도 지우거나 다시 돌리지 않고, 지금 다시 돌리면 같은 조건인지만 표시한다. Experimenter마다 따로 갖는다.

| 상태 | `TrialStore.reproducible(experimenter)` |
|---|---|
| 미수행 (성공한 fold가 없음) | 이름이 없음 |
| 재현 가능 | `True` |
| 재현 불가 | `False` |

- `experiment_hist.reproducible`(fold별)에 저장한다: `'built'`로 기록될 때 1, 에러면 NULL. 한 fold라도 0이면 그 Trial은 재현 불가다
- **판정은 버전을 옮기는 순간에 한 번** — `set_pipeline`(`pipeline_edges_stale`)과 `_move_data`(`data_stale`). 두 버전이 다 손에 있는 때라 옛 버전을 다시 불러올 일이 없다. 노드를 지우기 전에 `mark_not_reproducible`로 적는다
- **한 방향이다** — 정의를 되돌려도 재현 가능으로 돌아오지 않는다. 그래서 아직 `True`인 것만 바로 앞 버전과 비교하면 된다. `remove_trial_result` 후 다시 돌리면 새 기록이다
- 쓰는 곳: **`recollect`는 재현 가능한 Trial만** 다시 학습한다(파이프라인 버전 번호는 안 본다), 끝난 outer가 재현 불가인 미완성 Trial은 `exp()`가 거부한다(`_refusal`), `status()`의 `trials_not_reproducible`, `leaderboard()`의 `reproducible`
- `trial_store` 없이 연 Experimenter가 버전을 옮기면 표시할 수 없다

## Trial/Predictor 버전 스탬프 — 정의가 자기 버전을 들고 다닌다
`pipeline_version`은 이력 행에 붙는 메모가 아니라 **정의의 필드**다. 그래서
"버전이 다른 같은 이름"이 애초에 만들어지지 않는다.

```
저작   Project.set_trial   →  Trial.pipeline_version   = 최신 published (없으면)
       Trainer.train       →  Predictor.pipeline_version = 채택 버전 (없으면)
       Predictor.from_trial →  Trial의 것을 그대로 복사

실행   Experimenter.exp    →  trial.pipeline_version != self.pipeline_version → ValueError
       Trainer.train       →  predictor.pipeline_version != self.pipeline_version → ValueError
```

- **왜 이력 키가 아니라 정의인가**: `experiment_hist`의 PK에 버전을 넣는 안이 먼저 있었는데, 그러면 수집 데이터와 어긋난다 — `MetricCollector`의 PK는 `(node, idx, inner_idx, split)`, `OutputCollector`는 `{path}/{node}/{outer}_{inner}.pkl`, `StackingCollector`는 `{path}/{node}/{outer}.pkl`로 **전부 버전을 모른다**. 이력만 버전으로 가르면 이력은 두 실행을 주장하는데 메트릭은 하나만 남고 last-write-wins가 된다. 정의에 넣으면 그 충돌이 **생길 수 없다**
- **왜 각자 다른 데서 찍나**: 진실하게 아는 값이 서로 다르다. Project는 registry를 보니 "최신 published"를 알고, Trainer는 registry에 닿을 수 없지만 **자기가 채택한 버전**은 안다. 직접 저작한 Predictor는 곧 눈앞의 정의에 대한 것이라 후자가 맞는 값이다
- **`from_trial`은 복사한다** — 승격된 Predictor는 자기 후보가 실제로 평가된 버전을 요구한다. 최신으로 학습하려면 그 버전으로 실험을 다시 돌려야 하고, 옛 정의 그대로 배포하려면 Trainer가 그 버전을 채택하면 된다(강등이 없어 전부 채택 가능)
- **`Trainer.set_pipeline`만 재스탬프한다** — 채택이 명시적 결정이고 캐스케이드가 이미 아티팩트를 지웠으므로. Experimenter엔 대응물이 없다: 거기선 옛 결과를 **보존**하는 게 목적이라 Trial이 옛 버전에 남는 게 맞다
- **거친 판정이다 — 의도적이다.** 안 읽는 노드가 바뀌어도 Trial이 거부된다(노드 staleness는 `output_edges`를 타고, Predictor 캐스케이드는 `node_names()` 교집합이라 둘 다 정밀한데). 정밀하게 하려면 **옛 Pipeline 객체**로 `diff_from`을 해야 하는데 Experimenter는 자기 사본 하나뿐이라 못 불러온다 — 버전 스칼라 일치가 자기 디렉토리만으로 할 수 있는 유일한 검사이고, 여기선 정밀도보다 자족성이 값어치가 크다
- `ProcessorSpec`엔 안 들어간다 — 실행 입력이 아니라 게이트라서 `desc`/`tag`와 같은 자리다
