---
paths:
  - "mllabs/_trainer.py"
  - "mllabs/_predictor.py"
  - "mllabs/_predictor_store.py"
  - "mllabs/_inferencer.py"
  - "tests/test_trainer.py"
  - "tests/test_inferencer.py"
---

### Trainer (`_trainer.py`)
- **Project 의존성 없음. 주입받는 건 `datastore`와 `cache`**(Experimenter와 동형) — 생성자: `Trainer(path, name, datastore, data, data_version=None, splitter=None, splitter_params=None, cache=None)`. store(`TrainerStore(self.path)`)는 자기가 만들고, Pipeline은 `set_pipeline()`으로만
  - `data`/`data_version`은 Experimenter와 같다 — 데이터셋 이름(필수) + 버전(`None`이면 최신), meta에 `data_name`/`data_version`으로 저장
  - **생성자 = 신규 생성**, 복원은 **`Trainer.load_trainer(path, datastore, cache=None)`** staticmethod. `{path}/__trainer.db`가 없으면 `KeyError`이고, Experimenter와 같은 이유로 **store를 만들기 전에** 검사
  - 복원 시 split은 **재계산이 아니라 저장된 `split_indices`를 그대로** 씀 — splitter가 아예 없는 Trainer(단일 full-data fold)도 있고, 학습된 fold와 정확히 같아야 하므로
- 경로 `{project}/trainers/{name}`
- **`set_pipeline(pipeline)`**: 이미 로드된 `Pipeline` 객체를 받되 **`require_published_pipeline`으로 draft를 거부**(Experimenter와 같은 게이트, 버전 제한 없음 — 옛 버전을 채택하는 게 옛 정의로 평가한 Predictor를 학습하는 방법이다) — `pipeline_version`은 property로 `pipeline.version`에서 읽음. 버전 전환 시 `diff_from`으로 stale 제거(Experimenter와 같이, 지금 것이 비어 있으면 건너뜀). 미채택 기본값도 `Pipeline.empty()`이고 이건 생성자가 직접 넣으므로 게이트를 안 거친다
  - **데이터가 맞는지는 안 본다**(Experimenter와 같다, `train()`이 본다) — 컬럼 이름이 바뀌면 데이터와 파이프라인 중 하나가 먼저 옮겨 가야 하고, 데이터 쪽은 파이프라인과 맞아야 옮길 수 있으므로 파이프라인이 먼저다
  - **등록된 Predictor를 새 버전으로 재스탬프한다**(`_restamp_predictors`). 채택이 곧 "이것에 대해 학습하겠다"는 선언이라 들고 있던 Predictor도 따라간다 — 안 그러면 채택이 노드를 지운 뒤 `train()`이 버전 불일치로 거부해서 **버전 전환 경로 자체가 도달 불가능**해진다. `train()`의 게이트가 약해지지는 않는다: 그건 다른 동작(밖에서 승격돼 들어온 Predictor)을 막는 것이고, 그쪽은 그대로 거부된다
- **저장소가 넷**:
  - `_store`: `TrainerStore({path})` — meta + splits BLOB + `pipeline.pkl`
  - `node_store`: `NodeStore({path})` — Pipeline 노드 아티팩트+이력
  - `predictor_store`: `NodeStore({path}/__predictors)` — Predictor 아티팩트+이력. 같은 클래스, 다른 디렉토리
  - `predictor_defs`: `PredictorStore({path}/__predictors)` — Predictor **정의**
  - **디렉토리 분리는 강제** — 두 `NodeStore`가 한 디렉토리를 쓰면 `__node_hist.db` 파일명이 충돌. 덤으로 노드/Predictor가 디스크에서 구조적으로 갈림
  - 이 구조 덕에 Predictor 이력용 Trainer 이름 컬럼도, `exp/{name}`↔`trainers/{name}` 네임스페이스 충돌도, 전용 tracker도 필요 없다 — store가 이미 그 Trainer로 스코프돼 있어 `NodeInfoTracker`를 그대로 씀
- **선택 단계(`set_predictors()` 류)는 없다** — `train(predictors)`가 직접 받는다
- **`predictors`/`selected_nodes`는 property** — `predictors`는 `predictor_defs.list_predictors()`(상태로 안 들고 있음 → 리로드가 공짜), `selected_nodes`는 `_nodes_for(self.predictors)`로 매번 계산(Predictor가 없으면 전 노드)
- `predictor_names()`, `predictor_specs()`
- `train_folds`: `[TrainFold]` — split당 `TrainDataFlow` 하나
- **`train(predictors=None, n_jobs=1, gpu_id_list=None, logger=None)`**: 넘긴 Predictor 중 `pipeline_version`이 `None`인 것은 **채택 버전으로 찍고**, 채택 버전과 다른 것은 `ValueError` — **단 Job이 생기는 것에만** 걸린다(전 split이 built면 그 스탬프는 앞으로 돌릴 것에 대한 주장이 아니라 무엇이 그걸 만들었는지의 기록). Trainer는 프로젝트를 몰라 "최신 published"를 못 구하지만 자기가 채택한 버전은 알고, 직접 저작한 Predictor는 곧 눈앞의 정의에 대한 것이라 그게 맞는 값이다. 그 다음 노드 먼저(위상 순서), 그 다음 Predictor `Job` 실행. 두 실행은 별개 executor 호출이라 각자 자기 store와 자기 `NodeInfoTracker`를 받음. skip 판정은 양쪽 다 디스크 기반(`store.status(name, split_idx, 0) == 'built'`)
  - **학습된 이름의 재정의는 거부한다** — built split이 하나라도 있는데 저장된 `get_spec()`과 다르면 `ValueError`. 받아 주면 새 정의가 옛 모델 옆에 저장되고 `to_inferencer()`가 그 짝을 그대로 내보낸다. 바꾸려면 새 이름이거나 `reset_nodes([name])` 먼저. `desc`/`tag`/출처만 다르면 같은 정의라 갱신된다
  - **전부 검사한 뒤에 등록한다** — 하나라도 거부되면 아무 정의도 안 쓰이고, 넘긴 객체도 원래대로 돌아간다(`_common.unchanged_on_error`, `Project.set_trials`도 같다). 버전이 찍힌 채 남으면 다음 채택 뒤에 이유 없이 거부되므로
  - `predictors`는 `predictor_defs.register_all()`로 **upsert 등록**(replace 아님) — 이전 호출에서 학습한 Predictor의 정의와 아티팩트가 살아남는다. replace로 지우면 아티팩트만 남고 정의가 사라져 읽을 수 없게 됨
  - `predictors=None`이면 이미 등록된 것들을 그대로 이어서 학습(중단된 학습 재개)
  - `Trial`을 넘기면 `TypeError` — `Predictor.from_trial(trial, experimenter=)`로 명시 승격해야 출처가 기록됨
  - 학습 대상 노드는 **넘긴 predictors 기준**(`_nodes_for(predictors)`)이지 등록된 전체가 아님
  - `Job.flow`는 Predictor에도 **노드 flow**가 들어감(입력을 만드는 건 노드 그래프) — 아티팩트는 `predictor_store`로 간다. 노드 flow의 lazy 로드는 자기 store만 보므로 Predictor 모델은 거기 닿지 않고, 필요한 쪽(`process()`/`to_inferencer()`)이 `predictor_store`에서 직접 꺼낸다
- `get_status(node_name)` / `get_node_error(node_name)`: `_store_for(name)`으로 두 store 중 하나를 골라 조회 — Predictor 에러도 기록됨
- `process(data, v=None)`: `to_inferencer()`처럼 모든 split이 학습돼 있어야 한다(`_require_trained`) — 덜 학습된 것을 빼면 split마다 출력 컬럼이 달라진다. split마다 Predictor output을 `v`(DSL 문자열)로 필터 후 concat하여 yield. Predictor 모델은 노드 flow의 lazy 로드가 닿지 않는 store에 있으므로(그게 메모리에 안 딸려오게 하는 장치) `predictor_store`에서 꺼내 `flow.node_objs`에 직접 넣고, **edges는 정의에서 채운다** — 아티팩트에도 이 flow의 이력에도 없기 때문
- `to_inferencer(v=None)`: 학습된 Processor를 추출하여 Inferencer 생성. `_trainer_spec()`(문자열/원시값 dict)을 출처로 찍어 넣음
- **아티팩트가 사라지는 경로가 둘이고, 뜻이 반대다**:
  - `reset_nodes(nodes)`: **초기화**. 하위 종속 노드 포함, 리셋된 노드를 읽는 Predictor도 같이(`_reach_of`). Pipeline 정의는 그대로라 그 Predictor는 같은 모델로 다시 학습된다 → `init`으로 복귀. 노드도 Predictor도 아닌 이름은 `KeyError`
  - `set_pipeline(newer)`: **제거**. 읽는 노드나 DataSource 컬럼의 정의가 달라진 Predictor는 같은 모델을 못 만드므로 정의·아티팩트·이력을 전부 지운다. 이름은 바로 다시 쓸 수 있다
  - 대상은 등록된 Predictor가 읽는 노드가 아니라 **Pipeline의 모든 노드**다 — Predictor 없이 학습하면 전 노드가 빌드되므로, 안 읽는 노드에도 아티팩트가 있을 수 있다
- **`data_stale(version=None)`**: 데이터 버전을 옮기면 무엇이 영향받나 — 그 Predictor는 `init`으로("데이터 버전 이동" 섹션)
- **`stale_nodes(pipeline)` / `stale_predictors(pipeline)`**: 채택 전에 묻는 두 절반. `set_pipeline`과 같은 `_adoption_reach`를 쓰므로 미리보기가 실제와 갈라질 수 없다. 사후엔 답할 대상이 없음(이미 지워짐)
- **`_restamp_predictors()`**: 남은 Predictor를 채택 버전으로 옮긴다. 남았다 = 읽는 것이 두 버전에서 동일 정의 = 새 버전에서 학습해도 같은 모델이라 새 버전을 말해도 참
- **`predictor_status(name)` / `predictor_statuses()`**: 상태 조회. 매번 디스크에서 구하므로 학습이 중간에 끊겨도 맞다
- **`remove_predictor(name)`**: 정의+아티팩트+이력. 없는 이름은 `KeyError`
- 저장/로드: `save()`(meta + splits를 `_store`에 기록), 복원은 `Trainer.load_trainer()`. Pipeline은 `{path}/pipeline.pkl`, splitter/split_indices는 `__trainer.db`의 splits BLOB, **Predictor는 `predictor_defs`에서** 복원

### Predictor (`_predictor.py`)
Trainer가 학습하는 끝지점 출력 노드. `name`, `processor`, `method`, `adapter`, `params`, `edges`, `desc`, `tag`, `src_trial`, `src_experimenter`, `pipeline_version` (`__slots__`)

- **Trial과 왜 별도 클래스인가**: 둘 다 `get_spec()`이 구분 불가능한 `ProcessorSpec`을 내놓으므로 구조만으로는 나눌 이유가 없다. 나누는 건 **의미**다 — Trial은 *비교되는 후보*라서 `TrialStore`가 프로젝트 전역이고 모든 Experimenter의 fold별 결과를 모으는 반면, Predictor는 *이미 내려진 결정*이라 중요한 게 비교 가능성이 아니라 **출처**(어떤 후보가 이걸 정당화했는가). 그래서 `src_trial`/`src_experimenter`를 들고 레지스트리는 Trainer별
- `Predictor.from_trial(trial, name=None, experimenter=None)`: 실행 정의를 그대로 복사하고 Trial 이름을 `src_trial`로 기록(`name`으로 이름을 바꿔도 출처는 원래 이름으로 남음)
  - **`pipeline_version`도 그 복사에 포함된다** — 그래서 승격된 Predictor는 자기 후보가 *실제로 평가된* 버전을 요구하고, 다른 데서 학습하려 하면 `train()`이 거부한다. Trainer에서 그 버전을 채택하면 된다(전부 published라 아무거나 채택 가능). **별도 `src_pipeline_version`을 두지 않는 이유**가 이거다 — 요구 버전이 곧 평가된 버전이라 provenance 필드는 같은 값의 두 번째 사본이 된다
- `get_spec()` → `ProcessorSpec`(Trial/노드와 동일), `node_names()`: edges가 참조하는 노드 이름 집합

### PredictorStore (`_predictor_store.py`)
```sql
predictors(name PK, desc, processor, method, adapter, params, edges, tag,
           src_trial, src_experimenter, pipeline_version)
```
- 상태 이름의 상수는 이 모듈에: `INIT`/`TRAINED`/`ERROR`
- **정의뿐이고, 이력 테이블은 없다** — Predictor의 fold별 info는 그 Trainer의 `predictor_store`(`NodeStore`)의 `node_hist`에 아티팩트와 같이 있음. `TrialStore`가 두 절반을 다 갖는 것과 대비되는데, TrialStore는 프로젝트 전역이라 "어느 Experimenter가 돌렸나"를 답해야 하는 반면 여기는 store 자체가 이미 그 Trainer로 스코프돼 있어서
- **Trainer별인 이유**: Trial은 **결과가 중심**이라 여러 Experimenter의 성적을 한곳에 모아 비교해야 한다. Predictor는 **아티팩트가 중심**이고 서로 비교할 일이 없다 — 답하는 질문이 "*이* Trainer가 뭘 학습하나"라서 프로젝트 레벨로 공유할 이유가 없음. `Trainer`가 `self.predictors`를 상태로 안 들고 이 store를 직접 읽는 property로 둔 근거이기도 함
- `register`/`register_all`(upsert — `Trainer.train`이 쓰는 것)/`remove(name)`/`has(predictor)`/`get_by_name(name)`/`list_predictors()`
  - `register`는 `INSERT OR REPLACE`가 아니라 **`ON CONFLICT DO UPDATE`** — 행을 갈아 끼우면 맨 뒤로 가서 등록 순서가 바뀐다
- `get_by_name`/`list_predictors`는 dict가 아니라 **`Predictor` 객체**를 반환(`TrialStore`와 다름) — `Trainer.predictors` property가 그대로 내놓기 때문
- `ArtifactStore`를 상속하지 않음 — 아티팩트도 이력도 안 갖는 순수 정의 레지스트리

### Inferencer (`_inferencer.py`)
- 생성자: `(node_specs, selected_nodes, selected_predictors, n_splits, node_objs, v=None, trainer_spec=None)`
- **Pipeline 의존성 없음** — `node_specs`(`{name: ProcessorSpec}`)만 보유. 실제로 필요한 건 `spec.edges`뿐이라 배포 아티팩트가 가볍다
- `node_objs`: `{name: [processor_split0, processor_split1, ...]}` — Processor 리스트 (Trainer 독립)
- **`trainer_spec`**: 출처 — `{name, pipeline_version, data_name, data_version, n_splits, splitter, splitter_params}`. `Trainer.to_inferencer()`가 `_trainer_spec()`으로 찍어 넣고, 없으면 `None`
  - **문자열과 원시값만** 담는다(`splitter`는 `_obj_to_ref`로 ref 문자열, `splitter_params`는 `serialize_value`). 프로젝트를 떠나는 유일한 아티팩트라 "어느 Trainer가 어느 pipeline 버전으로 냈나"를 자기가 말할 수 있어야 하는데, 그러자고 Trainer나 splitter 객체를 싣고 다니면 배포 쪽이 프로젝트를 끌고 들어온다
  - `node_specs`가 **무엇을 하는가**를 말하고 이건 **어디서 왔는가**를 말한다 — 스펙만으로는 되짚을 수 없는 절반
  - `split_indices`는 안 담는다 — 원시값이지만 행 수만큼의 배열이라 스펙이 아니라 데이터다
- `process(data, agg='mean', nodes=None, blends=None)`: split 결과 자동 집계 (`nodes`는 Predictor 이름 필터)
  - `agg`: `'mean'`/`'mode'`/callable/`None`(list 반환). 단일 split이면 집계 없이 반환
  - `nodes`: str/list — 출력할 노드 선택 (None=전체). 미등록 노드 지정 시 ValueError
  - `blends`: `{이름: 이름 하나 | 리스트 | {Predictor: 가중치}}` — Predictor 출력 대신 가중 평균을 `{이름}__...` 컬럼으로 낸다(seed 평균, 모델 블렌딩). 형식과 검사는 `StackingAnalyzer.score`와 같은 `_common.blend_weights`. split마다 섞은 뒤 `agg`한다. Trial 그룹 이름은 모른다(프로젝트 밖이라). 출력 컬럼이 다르거나 라벨을 내는 분류기(`classes_`가 있는 `predict`)면 거부, `nodes`와 같이 못 쓴다
- 저장/로드: `save(path)`, `load(cls, path)` — 단일 `__inferencer.pkl`에 node_objs 포함. `load`는 `trainer_spec`을 `.get()`으로 읽어 provenance 이전에 쓴 피클도 그대로 열린다

#### Inferencer는 프로젝트 밖
**Project엔 Inferencer의 경로도, 팩토리도, 로더도, 색인도 없다.** Experimenter/Trainer가 전부 갖는 쌍을
여기만 안 갖는 건 누락이 아니라 판단이다 — 무엇을 저장할지는 이 코드베이스에서 **재구성 비용**으로 갈린다
(노드는 다시 fit하는 게 비싸서 `obj.pkl`을 남기고, Trial은 남길 가치가 있는 게 모델이 아니라 결과라 아무것도 안 남긴다).
`to_inferencer()`는 fit이 없다 — `predictor_store`/`node_store`에서 obj를 읽고 스펙을 모으는 재조립일 뿐이라,
프로젝트가 이걸 또 저장하면 이미 durable한 데이터의 두 번째 사본이 생기고 그 둘이 어긋날 수 있는 상태만 새로 생긴다.

- 필요할 때 Trainer에서 뽑고, 피클을 어디 둘지는 **사용자의 몫**이다(`inf.save(path)` / `Inferencer.load(path)`)
- 그래서 provenance가 색인이 아니라 `trainer_spec`으로 아티팩트 **안에** 있다 — 저장을 관리하지 않으니 매달 행이 없고,
  배포된 파일이 프로젝트에서 떨어져 나간 뒤에도 자기 출처를 말할 수 있어야 하는 건 그쪽이다
