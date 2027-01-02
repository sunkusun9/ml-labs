---
paths:
  - "mllabs/_store.py"
  - "mllabs/_flow.py"
  - "mllabs/_node_processor.py"
  - "mllabs/_executor.py"
  - "mllabs/_tracker.py"
  - "tests/test_executor.py"
  - "tests/test_node_processor.py"
---

### ArtifactStore (`_store.py`, 공통 인터페이스)
`NodeStore`/`TrialStore`가 공유하는 메소드 모양의 base class. 두 그룹:
- **아티팩트** (`write_objs`/`get_objs`/`get_obj`/`get_result`/`list_nodes`/`status`/`reset_node`) — **`NodeStore`만 전부 구현**. `TrialStore`는 상속만 하고 하나도 오버라이드하지 않음 — Trial은 아무 데도 아티팩트를 안 남기므로 서빙할 obj/result 자체가 없음. 상속해두는 이유는 base가 `NotImplementedError`를 던져서, `TrialStore`에서 호출하면 `AttributeError` 대신 의도가 분명한 에러가 나기 때문
- **`stores_artifacts`**(클래스 속성, base `False` / `NodeStore` `True`): 위 두 그룹 중 어느 쪽을 실제로 구현하는지를 코드가 읽을 수 있는 형태로 만든 것. 덕분에 호출부는 executor에 "그 job 종류의 기록을 소유한 store"를 그냥 넘기고, 저장할 게 있는지는 executor가 store에 물어본다
- **히스토리** (`record`/`get_hist`/`get_status`/`get_info`/`remove_hist`) — 둘 다 각자 자기 테이블에 대해 구현. `TrialStore`가 (이미 한 Experimenter에 스코프된 `NodeStore`엔 없는) experimenter 이름을 키로 하나 더 쓰기 때문에 override 시그니처가 서로 달라, base에선 `*args, **kwargs`로만 선언

### NodeStore (`_store.py`)
- `ArtifactStore`를 상속해 아티팩트 메소드를 전부 구현
- **Experimenter/Trainer 하나당 인스턴스 하나** — `outer_idx`/`inner_idx`를 매 호출마다 받아서 그 fold의 경로/이력을 그때그때 계산. Experimenter/Trainer가 각자 자기 base path(`exp/{name}`, `trainers/{name}`)로 생성자에서 한 번만 만들고, 그 안의 모든 fold가 같은 인스턴스를 공유
- 아티팩트: `{path}/{outer_idx}/{inner_idx}/{node_name}/`
  - `obj.pkl` — processor 객체, `result.pkl` — fit_transform/fit_predict 출력. **info.pkl 없음** — status/definition/started_at/fit_time/edges/train_shape/error는 전부 history에
  - `node_path(name, outer_idx, inner_idx)`가 경로 조립. `write_objs`/`get_objs`/`get_obj`/`get_result`/`list_nodes`/`status`/`reset_node` 전부 fold를 인자로 받는 instance 메소드
  - `status(name, outer_idx, inner_idx)`는 `None`/`'built'`만 반환(obj.pkl 존재만 봄) — `'error'`는 여기서 절대 안 보임
  - `NodeStore`는 열린 커넥션을 `self`에 들고 있지 않아 picklable — 서브프로세스 워커에 스폰 시점에 인스턴스 자체를 넘긴다(`ProcessWorker(conn, collectors, store, ...)`)
- **history**: SQLite `node_hist(node_name, outer_idx, inner_idx, pipeline_version, data_version, status, recorded_at, info)` — PK는 `(node_name, outer_idx, inner_idx)`(Experimenter/Trainer 이름 컬럼 없음 — store 자체가 이미 거기에 스코프돼 있음)
  - `record(name, outer_idx, inner_idx, pipeline_version=, status=, recorded_at=, info=)` — `info`는 `status` 제외 나머지 전부(`build_id`, `definition`, `started_at`, `fit_time`, `edges`, `train_shape`, `warnings`, 실패 시 `error`) JSON 인코딩. `NodeInfoTracker`(`_tracker.py`)가 기록
  - **두 시점이 다른 걸 답한다**: `info['started_at']`는 `_process()`(`_executor.py`)가 실제로 돌기 시작한 순간, `recorded_at`은 그 결과가 이 테이블에 쓰인 순간 — 성공/실패 둘 다 `_process()`가 `started_at`을 채워 넣고, `record()`가 인자 없으면 `recorded_at`을 그때그때 새로 찍는다(`CollectHist.collect_date`와 같은 방식·같은 포맷, `_common.utc_now()` 공유). 멀티워커에선 워커가 처리를 시작한 시점과 부모가 그 결과를 받아 적는 시점이 갈릴 수 있어 둘을 구분해 남긴다
  - `get_hist(node_name=, outer_idx=, inner_idx=, pipeline_version=, data_version=)`/`get_status(node_name)`/`get_info(node_name)`(`{(outer_idx, inner_idx): ...}`)/`remove_hist(node_name=, status=)`
  - `'error'`는 오직 여기서만 보임 — `Experimenter.error_nodes`/`Trainer.get_node_error`가 조회

### DataFlow / TrainDataFlow (`_flow.py`)
- **DataFlow**: 생성자가 `NodeStore` 인스턴스(`self.store`, Experimenter/Trainer 전체가 공유) + 이 fold의 `outer_idx`/`inner_idx`를 받음. `status`/`get_obj`/`get_objs`/`get_result`/`list_nodes`/`node_path`는 `self.store.X(name, self.outer_idx, self.inner_idx)`로 위임하는 얇은 메소드. `reset_node`만 위임 + `node_objs`/`_node_edges`에서도 같이 지우는 조합 동작
  - `node_objs`: `{name: obj}` — **`obj.pkl`의 캐시일 뿐**이고 result는 안 들고 있음. `_node_edges`: `{name: edges}`
  - **생성자는 아무것도 안 읽는다.** Experimenter/Trainer는 fold마다 flow를 하나씩 미리 만들기 때문에, 생성자에서 읽는 건 곧 그리드 전체를 읽는 것이다(5×3 그리드 × 10노드 = processor 150 + 중간 데이터셋 150). 읽기는 `_processor(name)`이 처음 필요할 때 하고, 안 건드린 fold는 끝까지 안 읽힌다
  - **`_processor(name)`**: `node_objs` → (없으면) `store.status`로 `'built'` 확인 → `load_obj(name)`. 안 빌드됐거나 이력 행이 없으면 **`KeyError`로 시끄럽게 실패**한다. 예전엔 `_resolve`가 조용히 `None`을 반환하고 `get_data`가 그 세그먼트를 건너뛰어서, 컬럼이 빠진 채로 아무 말도 없이 진행됐다
  - `_fold_edges(name)`: `edges`는 두 pkl 어디에도 없어서 `store.get_hist(...)`에서 온다 — processor를 읽을 때 **그 노드의 행만** 조회한다. fold 전체를 한 번에 읽어 두면 안 된다: 재빌드 도중엔 아직 다시 안 만든 노드의 행이 옛 정의를 말하고 있다(`reset_node`는 이력을 안 지운다)
  - 여기 올라오는 건 Pipeline 노드뿐이다 — Trial은 애초에 아무것도 안 남기고 Trainer의 Predictor는 자기 store에 있어서, 둘 다 이 store에 아티팩트를 두지 않는다(학습된 모델이 메모리로 딸려 들어오지 않음). 다른 데서 들고 온 걸 쓰려면 `node_objs`에 직접 넣으면 된다(`Trainer.process`) — store보다 먼저 조회된다
  - `get_data(source_data, edges)` → `{key: data}`
  - **`process`에 먹일 입력은 `X`만 푼다**(`_process_edges` — `X`가 없는 X-less 노드만 edges 그대로). `y`/`sample_weight`는 fit 전용이라, 타깃이 없는 새 데이터/외부 데이터도 `Trainer.process`와 `ProcessCollector`(`get_ext`)로 예측할 수 있다. `InferenceDataFlow`도 같은 함수를 쓴다
- **TrainDataFlow** (DataFlow 상속): 노드 빌드 기능 추가. `store`를 그대로 받아 `super().__init__(store, outer_idx=, inner_idx=)`로 넘김 — fold별로 자기 NodeStore를 새로 만들지 않음
  - `data_source`: DataWrapperProvider (train/valid/**test** 제공 — `test_idx` 보유). 셋 다 복사본이 아니라 **`RowSlice`**(`_data_wrapper.py`)를 낸다 — `get_columns`/`select_by_dtype`는 전체 데이터에서 답하고(컬럼·dtype이 같으므로), 행 복사는 `select_columns`에서 컬럼을 좁힌 **뒤에만** 한다. 세그먼트가 500개 중 3개 컬럼을 읽으면 3개만 복사
  - `outer_idx`/`inner_idx`는 NodeStore 키(아티팩트 경로, history row) 전용 — DataCache 키에는 안 들어감(`self.scope`가 대신함). **Trainer도 자연스러운 `(split_idx, 0)`을 그대로 쓴다**
  - `get_train(edges)`, `get_valid(edges)`, `get_test(edges)` — flow 하나로 job의 모든 입력을 만들 수 있어야 `Job`이 자족적이 됨
  - **`_resolve_typ(node, typ, memo)`: 셋 다 `DataCache`를 거치고, 노드의 입력도 같은 경로(`_get_data_typ(node_edges, typ, memo)`)로 만든다** — 그래서 조상도 캐시에서 꺼내지 다시 계산하지 않는다. `memo`는 호출 하나 동안의 `{node: output}`이라 캐시가 없거나 밀려났어도 한 호출 안에서 같은 노드(여러 key, 다이아몬드)를 한 번만 푼다. `DataFlow.get_data`/`InferenceDataFlow.get_data`도 같은 memo를 받고, `Trainer.process`/`Inferencer.process`는 split마다 memo 하나를 Predictor들이 공유한다
  - **복구 방법은 typ마다 다르다**
    - valid/test는 **재계산**(`obj.process`)
    - train은 **`result.pkl` 재읽기**. 재계산하면 안 된다 — train 출력은 `fit_process`가 낸 값이고, cross-fitting 노드에선 같은 행에 대해 `process`가 내는 값과 다르다(`CrossFitTransformer`는 fit 때 OOF, 이후엔 full model). 재계산은 downstream이 보는 숫자를 말없이 바꾼다
    - 단, `method`가 순수 `fit`인 노드는 fit 시점 출력이 없어 `result.pkl`이 `None`이고, 그때는 `process`가 곧 train 출력의 정의다 — 재계산이 대체재가 아니라 정답인 유일한 경우. **그 입력은 조상들의 train 출력(= fit 시점 출력, `result.pkl`)이다** — 그 노드가 fit할 때 본 것이 그것이고, cross-fit 조상을 train에 다시 `process`하면 cross-fit이 막으려던 leakage가 그대로 새어 들어온다
  - **게시(`set_objs`)는 없다** — 빌드는 아티팩트를 쓰고 끝, 다음에 읽는 쪽이 디스크에서 가져간다. 그래서 `node_objs`의 모든 항목은 버려도 안전하다

## Processor (`_node_processor.py`)
- **TransformProcessor**: `fit`, `fit_process`, `process`
- **PredictProcessor**: `fit`, `fit_process`, `process`
  - `method`는 `predict`/`predict_proba`/`fit_predict`뿐이고 **생성자에서 거부한다**(학습 전에 실패). `fit_predict`는 fit에서만 쓰이고 새 데이터는 `predict`로 채점하므로, `predict`가 없는 클래스(`DBSCAN` 등)도 생성자가 거부한다
  - 출력 컬럼명: 출력이 하나면 `{name}__{타깃들을 _로 이은 것}`, 타깃 수만큼이면 타깃마다 `{name}__{target}`. `predict`의 컬럼 수는 예측을 봐야 알 수 있어서 `output_vars`는 예측할 때 확정된다
- 둘 다 `_Processor._prepare()`(params/sampler 분리, ColSelector 해석, 객체 생성, fit 파라미터)를 공유한다
- **spec이 실제 값으로 풀리는 곳은 그 직전, `_executor._process()` 한 곳이다** — `resolve_processor(spec.processor)`/`resolve_instance(spec.adapter)`/`resolve_ref_values(spec.params)`(`_serialize.py`의 순수 함수)로 풀어서 Processor 생성자에 넘긴다. Pipeline은 이 셋을 절대 resolve 안 하고 spec 그대로 넘김("Lazy resolution" 섹션). 이 단계가 fit과 같은 try 안에 있어서 resolve 실패도 그 job의 `'error'`로 기록된다
  - **`resolve_node_adapter`(`adapter/__init__.py`)만 생성자 안에 남는다** — adapter가 `None`이면 processor 클래스명으로 기본 adapter를 찾는 실질적인 로직이라서(이미 인스턴스면 그대로 통과)
  - `mllab_sampler` 값도 params와 같이 풀려서 들어온다
- `fit`/`fit_process`에서 y 데이터를 `squeeze()` 후 전달 (sklearn DataConversionWarning 억제)
- `get_feature_names_out` 반환값은 `list()` 로 변환하여 사용 (list/ndarray 호환)
- `process()`: `adapter.get_process_data(data)` 로 입력 타입 변환 — polars 등 라이브러리별 호환성 처리
- `data_dict` (Experimenter): `{key: ((train, train_v), valid), ...}` / (Trainer): `{key: (train, valid), ...}` (inner fold 없음)
- **정답 누출 경고**(`_executor._warn_target_leak`): `X`와 `y`를 받는 노드가 `method='transform'`인데 processor가 자체 `fit_transform`을 가지면 경고한다(`TargetEncoder`, `CrossFitTransformer`). sklearn 기본 `fit_transform`(`TransformerMixin`)은 fit 후 transform과 같아서 제외. 클래스가 있어야 판정할 수 있어 정의 시점이 아니라 실행 시점이다
- **X-less 지원**: `edges`에 `'X'`가 없고 `'y'`만 있는 경우(e.g. `LabelEncoder`) `'y'`를 primary input으로 사용
  - `fit`/`fit_process`: `'X'` 없으면 `'y'` 데이터를 squeeze하여 전달, `output_vars`를 `y_columns`로 설정
  - `process`: `X_`가 비어 있으면 컬럼 하나짜리 입력을 1차원으로 꺼내(`_single_column`) transform — `squeeze()`는 한 행짜리를 스칼라로 만들어서 안 쓴다
- `y_columns`가 str인 경우(polars Series 등) `_as_list`로 `[y_columns]` 처리
- `DataWrapper.from_output`은 얕은 복사본에 이름을 붙인다 — transformer가 입력을 그대로 돌려줘도 호출자의 컬럼명은 안 바뀐다

### TransformProcessor 출력 컬럼 규칙
- transformer는 transform 결과로 **자신이 만든 컬럼만 반환**한다(입력 컬럼 포함 X) — downstream에서 concat이 책임
- `get_feature_names_out`이 있으면 `{node}__{col}` 접두사 부여
- 없어도 `output_vars`가 None이고 result에 `.columns`가 있으면 같은 접두사를 fallback으로 적용(`fit_process`/`process` 공통, `process`에선 `self.output_vars` 대신 local 변수로 처리)

## 실행 (`_executor.py`, `_tracker.py`)

### Job
`Job(name, spec, outer_idx, inner_idx, flow, need_gpu=False)` — 노드와 Trial/Predictor 공용 job 단위.
`spec`은 `Pipeline.get_node_spec()`/`Trial.get_spec()`/`Predictor.get_spec()`이 준 `ProcessorSpec`을 job 생성 시점에 1회 계산해 박아 넣은 것(따로 `node`/`trial` 객체를 들고 있지 않음). `flow`(`TrainDataFlow`) 하나로 `get_train`/`get_valid`/`get_test(edges)`를 다 만들 수 있어 job이 자족적이다. 결과가 **어디로 가는지는 job이 아니라 executor의 `store`**가 정한다 — job의 flow가 읽는 store와 같으란 법이 없다.

### `_execute_single(jobs, store, gpu_id_list=None, collectors=None, tracker=None, chained=False)`
단일 프로세스로 `Job` 리스트를 실행. 세 종류가 전부 같은 `_process`를 타고, 호출부가 바꾸는 건 **결과가 어디로 가느냐**뿐이다.

- **`store`는 그 job 종류의 기록을 소유한 store** — 노드/Predictor는 `NodeStore`, Trial은 `TrialStore`. 아티팩트 기록은 `store.stores_artifacts`가 True일 때만(Trial은 False라 아무것도 안 남는다)
- **`chained`는 "이 job들이 flow를 통해 서로 먹이는가"** — Pipeline 노드에서만 True. 하는 일은 하나: edges가 참조하는 게 다 빌드될 때까지 대기(`_Readiness`). 끝내 못 돌린 job은 `'Blocked'` 에러로 기록한다. leaf(Trial/Predictor)는 안 함
  - 대기 게이트를 leaf에 걸면 안 되는 이유: 참조 노드가 끝내 안 빌드되면 그 job이 에러 하나 없이 조용히 사라진다 — `_job_inputs`가 `KeyError`를 내고 prep error로 기록되는 게 올바른 동작
  - **끝난 job을 flow에 건네주지 않는다** — 디스크의 아티팩트가 다음 job이 읽을 것이고, flow가 필요할 때 알아서 읽는다. 그래서 `chained`가 걸린 곳에선 `store.stores_artifacts`가 참이어야 하는데, chained는 곧 Pipeline 노드이고 그건 `NodeStore`로 가므로 성립
- **완료 표시는 `_Execution.done` 집합**(`(outer_idx, inner_idx, name)`) — 단일/멀티 양쪽 다. `flow.node_objs` 등록 여부로는 안 되는데, flow는 leaf를 아예 안 담고 lazy 로드 때문에 담긴 이유도 여러 가지가 되기 때문
- **`collectors`는 별개**로 Collector 얘기만 한다 — 매칭된 job에서만 돈다. Trial에만 있다
- **job의 결과를 처리하는 곳은 `_Execution` 하나다**(단일/멀티 공용) — `succeed`/`fail`/`ready`/`unfinished`/`fail_blocked`. `fail`은 에러 기록, tracker, 매칭된 Collector의 `abort_node`를 같이 한다. 에러 info의 모양은 `_failure`가, 학습과 아티팩트 저장은 `_fit`이 맡는다
- **반환값은 job 종류와 무관하게 항상 `{(outer_idx, inner_idx, name): error_info}`** — 실패한 job이 ready-루프에서 영원히 재시도되지 않으려면 키가 fold까지 포함한 job 신원이어야 하고, 반환도 그 신원 그대로여야 한다(축약하면 같은 outer fold의 다른 inner fold 실패가 사라지고, 호출부의 `len(jobs) - len(errors)` 집계도 틀어짐). 호출부는 이름만 필요할 때 `{n for _, _, n in errors}`로 뽑는다

**test split은 필요할 때만 만든다** — `_job_inputs`는 매칭된 Collector 중 `need_output_test`가 있을 때만 `get_test`를 부르고, 아니면 test를 `{}`로 둔다(읽을 곳이 없음). 안 쓰는 test를 계산하고 멀티워커에선 pickle해 보내던 것을 막는다 — 그래서 커스텀 Collector가 `context['input'][2]`를 읽으려면 `need_output_test`를 켜야 한다

**호출부별 조합**: `build()` = `node_store` + `chained=True` / `exp()` = `trial_store`(저장 없음) + collectors / `train()` 노드 = `node_store` + `chained=True` / `train()` Predictor = `predictor_store`

### `_execute_multi(jobs, n_jobs, store, gpu_id_list=None, collectors=None, tracker=None, ..., chained=False)`
워커 풀 실행. `store`/`chained`/`collectors`의 의미와 반환 모양은 `_execute_single`과 동일.
- **끝난 job의 아티팩트를 되읽지 않는다** — 부모는 오케스트레이션만 한다. 워커 결과를 매번 읽어 flow에 올리면, 정작 다음 job이 스스로 할 수 있는 로드 하나 때문에 부모가 그 Experimenter/Trainer의 모든 모델과 중간 출력을 떠안게 된다
- **ready-job 계산은 매 dispatch 사이클마다 처음부터 다시 스캔**(`_collect_ready()`) — 노드는 형제 노드가 끝나야 readiness가 바뀌므로 목록을 한 번만 만들어두는 방식이 안 맞는다. leaf에도 그대로 맞음(서로 의존 안 하니 한 번 ready면 계속 ready)
- **워커 배정 fallback**: "내 타입" job이 아직 남아있으면 그 타입 몫 worker를 다른 타입에 안 뺏긴다(`elif free_cpu and not cpu_ready and gpu_fallback_cpu`). ready 목록을 매 사이클 재계산하는 탓에 같은 `_try_dispatch()` 호출 안에서 GPU pass가 막 dispatch한 job이 CPU pass의 판정엔 반영 안 되지만(다음 'done'/'error' 이벤트에서 바로잡힘) 무시할 수준
- `ProcessWorker(conn, collectors or [], store, ...)`로 store를 그대로 넘김 — 워커 메시지 튜플은 `spec, outer_idx, inner_idx, train_data, valid_data, test_data, ext_data`(워커가 `store.write_objs(spec.name, ...)`로 직접 쓰므로 경로를 미리 조립해 보낼 필요 없음)
- `ProcessWorker`(spawn): job 경계에서 `del` + `gc.collect()`로 이전 job의 데이터·모델을 놓아줌(안 하면 피크 = 이전 데이터 + 모델 + 새 데이터). 워커 로그 fd는 dup2 직후 close

#### 워커 사망 처리
`wait()`는 파이프가 닫힌 것도 ready로 돌려주므로, OOM kill이나 네이티브 라이브러리 segfault로 워커가 죽으면 `recv()`가 `EOFError`를 던진다. 이걸 예외로 전파시키면 정리 코드에 도달하지 못해 나머지 워커가 종료 sentinel을 못 받고 영원히 블록된다(주피터 커널은 안 죽으므로 `daemon=True`도 소용없어 메모리와 CUDA 컨텍스트를 잡은 채 남는다).
- 사망을 **예외가 아니라 정상 결과**로 취급: in-flight job을 `WorkerLost` 에러로 기록하고, 그 conn을 `all_conns`에서 제거(EOF는 지속 상태라 안 빼면 무한 스핀), 남은 워커로 계속 진행. 전멸하면 못 돌린 job까지 에러로 남겨 호출부 집계가 안 틀리게 함
- **정리는 `try/finally`** — 루프를 빠져나가는 경로가 여럿(이력 SQLite 쓰기, Collector push, tracker 호출)이라 "끝까지 도달했나"에 정리를 걸면 안 된다. `send(None)` → `join(_JOIN_TIMEOUT=10)` → 살아있으면 `terminate()` → `close()`, 각 단계 예외 안전
- 기동 시 `'ready'` 대기도 같은 처리 — spawn은 모듈을 재import하므로 Collector 클래스가 모듈 최상위가 아니면 자식이 `'ready'` 전에 죽는다
- **미해결**: 루프 안 부모쪽 작업(`c.push`/`tracker.*`/`abort_node`)의 개별 예외는 여전히 실행 전체를 중단시킨다. `finally` 덕에 누수는 없지만 job 단위로 흡수하지는 않음

#### Collector 실행
- **`_run_collectors`는 `outcomes`를 반환** — 매칭된 Collector당 하나씩 `{collector, status, elapsed, info}`. 실제 캐칭은 `_safe_collect`가 `ext`/`collect`/`push` 세 구간에 대해 하고, 공용 `obj.process` 준비(`output_test`/`output_train`)가 깨지면 매칭된 전원에게 `phase='output'` outcome을 발급한다 — 이 준비는 Trial이 이미 `'built'`로 기록된 **뒤에** 돌기 때문에 여기서 예외가 새면 실행 전체가 죽는다
- 멀티워커: 워커가 결과는 `('collect', ...)` 메시지로, outcome은 `('collect_hist', node, o, i, outcomes)` 메시지로 보낸다(같은 파이프라 순서 보장). 부모는 `('collect', ...)` 처리에서 `c.push()`를 try로 감싸 실패를 `push_errors`에 담아뒀다가 `collect_hist` 도착 시 해당 outcome을 교체해 기록. **결과가 picklable하지 않아 `('collect', ...)` send 자체가 실패해도** `_safe_collect`가 `phase='push'`로 잡고, outcome은 문자열뿐이라 따로 전달된다
- 기록은 항상 부모(`tracker.collect(...)` → `TrialHistTracker`) — 워커가 SQLite를 직접 쓰면 N프로세스 경합이 생긴다

### _tracker.py
- `ExecuteTracker` 기반. `LoggerExecuteTracker` — 워커 이벤트→logger, `typ`에 따라 `logger.info`/`warning` 라우팅
- `RecordingTracker` — 이력을 적고 나머지는 감싼 tracker에 넘기는 공통 부모. 상속하는 쪽은 어디에 적을지(`_record`)만 정한다
- `NodeInfoTracker` — 노드/Predictor 실행 이력을 그 Experimenter/Trainer의 `NodeStore.node_hist`에 기록
- **`TrialHistTracker(tracker, store, experimenter, pipeline_version, collect_hist=None)`** — 로깅 tracker를 감싸 `done`/`error` 시점에 `TrialStore`에 이력 기록. 이벤트 시점이라 멀티워커도 그대로 커버되고, 사후에 디스크를 다시 읽지 않아도 된다
  - `collect_hist`(실행 중인 Experimenter의 `collectors.hist`)를 주면 `collect(node_name, outer_idx, inner_idx, outcomes)` 이벤트에서 `CollectHist`에도 기록. 별도 wrapper 클래스를 두지 않은 이유: 스탬프가 이 클래스가 이미 들고 있는 `pipeline_version` 그대로고, 부모 프로세스 이벤트 스트림을 타야 하는 이유도 같다. `experimenter`는 안 넘어간다 — 그 hist가 이미 그 Experimenter의 것
  - `ExecuteTracker.collect(...)`는 base에 no-op — 노드/Predictor 경로엔 매칭될 Collector가 없어 실제로 호출되지 않음
