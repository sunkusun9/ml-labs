---
paths:
  - "mllabs/_connector.py"
  - "mllabs/collector/**"
  - "mllabs/analysis/**"
  - "tests/test_collector.py"
  - "tests/test_analysis.py"
  - "tests/test_metric_target.py"
---

### Connector (`_connector.py`)
- `__init__(node_query=None, edges=None, processor=None)` — 3요소 선택적 매칭. `role` 같은 노드/Trial 구분 파라미터는 없다(Collector가 Trial job에만 붙으므로 걸러야 할 대상 자체가 없음)
- `processor`: **`"module.ClassName"` 문자열만** (클래스 인스턴스 아님) — resolve 안 하고 그대로 저장
- `match(spec)`: `ProcessorSpec`을 받아 설정된 요소만 검사, 모두 충족 시 True
  - node_query: str(regex) 또는 list(in)
  - processor: `spec.processor`(문자열)와 **문자열 그대로 비교**(정규화 없음 — `set_grp`/`set_node`에 준 것과 같은 문자열 형태를 넘겨야 매칭). 프로젝트 코드만 예외로, 버전 없는 이름이 모든 버전에 맞는다("CodeStore" 섹션)
  - edges: `{key: dsl_string}` — 각 key에 대해 노드의 resolved `edges[key]` 문자열과 **정확히 일치**해야 함 (contain 기반 아님)

### Collector (`collector/` 패키지)
- **Collectors** (`_registry.py`): Collector 인스턴스를 소유하는 레지스트리. **Experimenter 하나당 하나** — `e.collectors`(`{exp path}/collectors`)
  - `Collectors(path=None, datastore=None)` — path 있으면 등록 시 `{path}/{name}`이 기본 저장 위치. **생성자가 곧 복원** — 그 path의 `CollectorStore`에서 등록돼 있던 걸 전부 되살림(별도 `load()` 없음). `datastore`는 데이터셋을 읽는 Collector만 쓴다(Experimenter가 자기 것을 넘김)
  - **왜 Experimenter 소유인가**: Collector가 쓰는 건 전부 노드 이름만으로 키잉된다(`MetricCollector` PK `(node, idx, inner_idx, split)`, 파일 기반은 `{path}/{node}...`). 그래서 둘을 가르는 건 **경로뿐**이고, 레지스트리를 공유하면 이름이 겹치는 Trial마다 서로의 결과를 덮어쓴다 — 무증상으로, 그리고 하필 비교가 필요한 바로 그 경우에. `NodeStore`와 같은 배치이고, 덕분에 standalone Experimenter가 collector까지 자족한다
  - `set_collector(name, collector, connector, path=None, params=None, data_version=None, exist='skip')` — 부품에서 조립. `collector`는 `"module.ClassName"`, `connector`는 문자열 ref 또는 `{__ref__}`, `params`엔 `resolve_ref_values` 적용
  - **데이터셋은 이름으로 참조한다** — Collector 클래스가 `data_param`(base `None`, `ProcessCollector`는 `'ext_data'`)으로 어느 param이 데이터셋 이름인지 선언한다. params엔 이름 문자열만 들어가고, 버전은 등록 시점에 `datastore.resolve_version`으로 확정해 entity의 `data_version`에 박는다(`None`이면 그때의 최신). `_build`가 그 param을 **데이터가 아니라 로더**(`functools.partial(datastore.get, name, data_version)`)로 바꿔 생성자에 넘긴다 — 등록과 복원이 같은 경로. 레지스트리는 Experimenter를 열 때마다 만들어지므로, 데이터를 여기서 읽으면 안 쓸 외부 데이터셋까지 열 때마다 올라온다. 읽는 건 Collector가 처음 필요할 때(`ProcessCollector.get_ext_data()` — 매칭된 Trial의 입력 준비, 또는 `get_output`). 그래서 복원 시점엔 파일이 없어도 에러가 안 나고 처음 쓸 때 난다. 버전을 바꾸려면 `exist='replace'`로 재등록
    - `data_param`이 없는 Collector에 `data_version`을 주면 `ValueError`, 데이터셋이 필요한데 `datastore`가 없으면 `ValueError`, 없는 이름은 `KeyError` — 전부 기존 등록을 지우기 **전에** 검사
  - **등록 즉시 영속화** — `set_collector`가 store에 write-through. `Collectors.save()`는 없다. path 없는 레지스트리는 메모리 전용
  - `get_collector`/`names()`/`in`/`len`/`iter`
  - **`remove_collector(name)`**: 정의 행 + 그 이름의 `hist` 행 + 그 Collector의 `path` 디렉토리(그 Collector가 소유한 저장 위치 — 사용자가 `path=`로 지정했어도)를 전부 지운다. `exist='replace'`도 이걸 거치므로, 정의가 바뀐 Collector 밑에 옛 결과가 남지 않는다
  - **`stored_data_bindings(path)`**(staticmethod): 그 path 레지스트리의 `{collector: (dataset, version)}` — 정의 행만 읽고 아무것도 조립하지 않는다(`Project.data_bindings`가 씀)
  - **`resolve(names)`**: 미등록 이름이면 `KeyError` — 조용히 넘어가면 "아무것도 수집 안 됨"과 구분이 안 되기 때문. `None`이면 전부, 문자열이면 이름 하나(`_common.as_names`)
  - **`remove_results(node_name)`**: 그 노드로 수집된 것 전부 삭제 — `hist` 행 + 각 Collector의 `reset_nodes([name])`. 두 절반을 다 보는 게 레지스트리뿐이라 여기 있다(정의는 안 건드림). `Experimenter.remove_trial_result`/`Project.remove_trial`이 이걸로 수렴
  - `match(spec, names=None)`
  - **`hist`**: 같은 path의 `CollectHist`. path 없으면 `None`

- **CollectHist** (`collector/_collect_hist.py`): 수집 이력
  ```sql
  collect_hist(collector_name, node_name, outer_idx, inner_idx,  -- PK
               pipeline_version, data_version, status, collect_date, elapsed, info)
  ```
  - **`experimenter` 컬럼이 없는 이유**: 레지스트리가 이미 Experimenter 하나에 스코프돼 있어 어느 것인지는 **db가 어디 있느냐**로 답한다 — `node_hist`에 이름 컬럼이 없는 것과 같다
  - **키가 fold 단위인 이유**: Collector가 자기 상태를 다루는 단위는 노드/outer(`has_node`/`abort_node`/`reset_nodes`/`_flush_outer`)지만, 실패는 fold 하나에서 나고 그게 어느 fold였는지가 분석의 시작점. 노드로 접으면 그 정보가 사라짐
  - `status`: `'collected'`(결과 반환) / `'empty'`(예외 없이 `None`) / `'error'`. **`empty`를 따로 가르는 게 핵심** — 실패와 "수집할 게 없음"이 둘 다 `None`이면 구분이 안 된다(보통 `output_var` 설정 실수)
  - `info`(에러 시 JSON): `{phase, type, message, traceback}`. `phase`는 `'output'`(공용 `obj.process` 준비) / `'ext'`(ProcessCollector의 `output_ext`) / `'collect'` / `'push'` / `'run'`(`recollect`의 재학습 실패)
  - `elapsed`는 **`collect()` 호출 시간만** — 단일/멀티 워커에서 같은 의미가 되도록(멀티에선 push가 부모에서 돎)
  - `record_all(rows)`가 커넥션 하나 + `executemany`로 쓴다(`record`는 한 행짜리 위임). `TrialHistTracker`가 fold 하나의 outcome을 한 번에 넘긴다
  - `record`/`record_all`/`get_hist(collector_name=, node_name=, status=, pipeline_version=, data_version=)`/`get_status(collector_name, node_name=)`/`get_info`/`get_errors(collector_name=)`/`remove_hist(collector_name=, node_name=, outer_idx=)`
  - `get_status`/`get_info`의 키는 `(node_name, outer_idx, inner_idx)`
  - **`exp()`에겐 게이트가 아니라 로그** — `experiment_hist`와 달리 이걸 보고 뭘 스킵하지 않는다(이걸로 대상을 고르는 건 `recollect`뿐). 다만 "`'built'`로 스킵된 fold엔 수집 기록이 없다"가 조회로 드러나서, 이미 다 돌린 실험에 collector를 새로 붙여 `exp()`를 다시 불렀을 때 아무것도 수집 안 되는 상황이 무증상으로 지나가지 않는다

- **CollectorStore / CollectorEntity** (`collector/_store.py`): Collector 정의 저장소
  - `collectors(name PK, collector TEXT, connector TEXT, params TEXT, path TEXT, data_version INTEGER)` — `params`는 파일이 아니라 `TEXT` 컬럼(`serialize_to_json`/`deserialize_from_json`), `PipelineBuilder`가 노드/그룹 params에 쓰는 것과 같은 메커니즘
  - **`path`는 사용자가 `path=`로 지정했을 때만 저장된다**(절대 경로로). 기본 위치면 NULL이고 `CollectorEntity.location(레지스트리 경로)`가 `{path}/{name}`을 계산한다(이 규칙은 여기 한 곳에만 있다) — 저장해 두면 다른 작업 디렉토리에서 연 프로젝트는 결과를 못 찾고, 복사한 프로젝트는 원본 디렉토리를 가리켜 `remove_collector`가 원본을 지운다
  - **인스턴스를 저장하지 않는다** — 조립 부품(entity 행 + params JSON)만 남기고 로드 때 `Collectors._build(entity, params)`로 **다시 조립**. `set_collector`와 완전히 같은 경로를 타므로 등록과 복원이 구조적으로 같아진다. 실행 중 인스턴스에 붙는 값(`_fold_counts` — outer별 inner 수)은 영속화 대상이 아님
  - `params`는 **plain data + ref spec만 허용** — `_validate_params`가 `PipelineBuilder`와 같은 규칙으로 강제한다(#131). 산 데이터셋은 params에 못 넣고 `DataStore` 이름으로 참조한다(위 `data_param`). `collector`/`connector`/`path`/`data_version`은 평문 컬럼이라 params를 역직렬화 안 해도 목록/내용 조회 가능(`list_entities()`)
  - `CollectorEntity`(`__slots__`: `name`/`collector`/`connector`/`path`/`data_version`) — 한 행의 표현. `of(...)`가 준 대로의 **문자 원형**으로 정규화(클래스면 `_obj_to_ref`, `Connector` 인스턴스면 `{__ref__, __params__}`)
  - `register(entity, params)` / `get_entity` / `list_entities` / `get_params` / `names` / `remove`
  - **Collector 클래스는 모듈 최상위여야 한다** — 함수 안에서 정의한 서브클래스는 ref로 resolve할 수 없고, 멀티워커 실행이 collector를 pickle해 워커로 보내므로 어차피 필요한 조건. `Collector.__getstate__`/`_SAVE_EXCLUDE`가 그 경로를 위해 존재

- **Collector** (`_base.py`): 기본 클래스
  - `__init__(name, connector)`, `path`는 `Collectors.set_collector` 시 설정
  - 라이프사이클: `collect(context)` → `push(node, outer_idx, inner_idx, result)` → (inner 버퍼가 차면) `_flush_outer(node, outer_idx, inner_list)` — 집계형(Stacking/ModelAttr/Process)은 여기서 outer 하나를 바로 디스크에 쓴다. 메모리에 남는 건 미완성 outer의 inner뿐이라 세션이 끝나도 잃는 건 그것뿐이고, 그건 `_make_jobs`의 outer 단위 재실행이 다시 채운다
  - `abort_node(node, outer_idx)`: Trial이 그 fold에서 실패하면 executor가 부른다 — **그 outer의 버퍼만** 버린다. 다른 outer의 미완성 inner는 그대로(그쪽 형제가 `'built'`라 안 버리면 다시 못 채움 — 이 outer는 다음 `exp()`가 통째로 다시 돈다)
  - **에러 처리**: `_executor._safe_collect`가 `ext`/`collect`/`push` 세 구간을 전부 try/except로 감싸 `CollectHist`에 기록하고 실행을 계속한다. 이력은 항상 부모 프로세스가 쓰므로(`TrialHistTracker`) 단일/멀티 두 모드가 같은 경로. Collector 인스턴스에 경고를 쌓는 필드는 없다(워커로 pickle돼 나가면 거기서 버려지므로 성립하지 않음)
  - `push`를 감싸는 건 기록 목적만이 아니다 — 멀티워커에선 부모 메시지 루프가 `c.push()`를 부르므로, 여기서 예외가 나면 워커에 종료 sentinel이 못 가서 좀비 프로세스가 남는다
  - `on_attach(experimenter)`: `exp()`가 호출 — experimenter identity 비교로 중복 재계산 방지; `_on_attach(experimenter)` no-op 훅을 subclass에서 override
  - `_experimenter`: pickle 제외 (`__getstate__`/`__setstate__` — 워커로 보낼 때 None으로 초기화). `exp()`가 워커 기동 전에 `on_attach`를 부르므로 빠뜨리면 워커마다 Experimenter 전체가 실려 간다 — 서브클래스가 `__getstate__`를 오버라이드할 땐 `super().__getstate__()` 위에서 더 빼야 한다(`ProcessCollector`가 `_ext_data`를 빼는 방식)
  - `has_node(node)`: 수집 결과 보유 여부
  - `reset_nodes(nodes)`: base는 `self._buf`에서 해당 노드 제거 — 서브클래스는 `super().reset_nodes(nodes)` 먼저 호출 후 자신의 disk/cache 정리
  - `save()`/`load()`는 없다 — 정의는 `CollectorStore`가, 데이터는 각 서브클래스가 자기 `path`에 이미 즉시 기록한다
  - `_get_nodes(nodes, available)`: None/list/str(regex) 패턴 매칭 — 전 서브클래스 공용
  - 디렉토리 기반 저장(`{path}/{node}/...`)을 쓰는 서브클래스(Stacking/ModelAttr/Output/Process/SHAP)는 base의 `_get_saved_nodes`/`_has_node_dir`/`_remove_node_dirs`를 공유한다. `MetricCollector`만 db라 자기 것을 쓴다. inner 집계는 모듈 함수 `aggregate(data_cls, method, iterator)`(mean/mode/simple) 하나
  - context: `{node_spec, processor, info, input, targets, outer_idx, inner_idx, output_train, output_valid, output_test, output_ext}` — `node_spec`은 `ProcessorSpec`, `info`는 `_process()`의 info dict, `targets`는 `{target edge: (train, valid, test)}`

- **MetricCollector** (`_metric.py`): 메트릭 수집
  - `output_var`(DSL 문자열 또는 None), `metric_func`, `include_train`, `target`(DSL 문자열 또는 None)
  - 예측값은 `eval_expr(parse(output_var), output_test, processor=context['processor'])`로 컬럼 선택. `include_train`이면 train/valid도
  - **`target`은 지표가 볼 `y_true`다** — 안 주면 Trial의 `y` edge(`context['input']`). 모델과 지표가 보는 타깃이 다를 때 쓰고(중도절단 타깃 등), 그러면 `y`가 다른 Trial들을 Collector 하나로 채점할 수 있다
    - 워커는 job에 실린 입력만 받으므로 부모가 준비한다: `need_target`이면 `_job_inputs`가 `target` edge마다 한 번 풀어 `context['targets']`로 보낸다. train/valid는 `include_train`일 때만. 못 푸는 `target`은 학습 전에 job 에러가 된다
    - 데이터 버전을 옮길 때의 판정은 Trial의 `edges`만 본다 — `target`에만 있는 컬럼이 바뀌면 옛 점수가 그대로 남는다(`exist='replace'` 후 `recollect`)
  - `_on_attach`: `metric_func`에 `on_attach`가 있으면 자동 전파
  - 저장: `push()` 오버라이드로 inner fold 결과 발생 시 즉시 `metrics.db` INSERT. 테이블은 db 파일이 없을 때만 만든다(push마다 `mkdir`+`CREATE` 안 함). `get_metrics`는 노드 전체를 쿼리 하나로 읽는다
  - 쿼리: `get_metric(node)`, `get_metrics(nodes)` — **fold별 원본만** 준다. 컬럼은 `(outer, inner, split)` MultiIndex이고 번호는 저장된 fold 번호 그대로(빠진 fold는 빠진 채). 집계는 `MetricAnalyzer`의 몫("분석기" 섹션)

- **ProbToLabel** (`_metric.py`): predict_proba → label 변환 후 metric 적용
  - `__init__(metric_func, var, thresholds=None)` — `metric_func`를 래핑하는 callable class
  - `var`: DSL 문자열 (예: `'{target}'`) — `on_attach`에서 fold (0,0)의 `get_train_data`/`get_valid_data`/`get_test_data`를 **합쳐서** resolve. 셋을 합치면 전체 행이라 한 test split에 안 들어간 드문 클래스도 빠지지 않는다(test만 보면 클래스가 모자라 argmax가 엉뚱한 라벨로 매핑된다)
  - `thresholds`: None=argmax, float=binary threshold, list=multiclass per-class threshold
  - `on_attach`에서 experimenter로부터 label classes 추출 (정렬 순서 = predict_proba 열 순서)
  - binary: 2D proba `(n, 2)` 자동 처리 (col 1 추출), 1D sigmoid도 지원
  - multiclass per-class threshold: threshold 초과 클래스 중 최대 확률 선택, 없으면 argmax fallback

- **StackingCollector** (`_stacking.py`): 스태킹 데이터 수집
  - `__init__(name, connector, output_var, method='mean', target=None)` — experimenter 불필요, `_on_attach` 없음
  - **집계는 읽기 시점으로 미룬다** — `_flush_outer`는 inner 결과를 집계하지 않고 **리스트 그대로** `{node}/{outer_idx}.pkl`에 outer마다 바로 쓴다(전 outer를 메모리에 모았다가 한 번에 쓰면 세션이 끊길 때 끝난 outer까지 잃는다). **원본을 남기는 이유는 inner 집계 방법(mean/mode/simple)에 따라 stacking 입력과 메타 모델 성능이 달라질 수 있어서**, 다시 돌리지 않고 비교하려는 것 — `get_dataset(..., method=)`로 꺼낼 때 고른다(`None`이면 생성자의 `method`). 대가는 디스크·읽기 피크 ×n_inner(inner split이 없으면 차이 없음). `get_dataset(experimenter, ...)`가 experimenter에서 `data_cls`/`n_splits`/index/target을 얻어 그때 집계·결합(index/target은 설정이 아니라 데이터셋 크기의 배열이라 인스턴스에 들고 있지 않음)
  - inner 집계는 base의 `aggregate(data_cls, method, ...)`
  - **target**: `target` param, Connector의 `edges['y']`, Pipeline DataSource의 `targets` 순으로 찾고, 다 없으면 `get_dataset(include_target=True)`가 `ValueError`. 읽을 때만 쓴다(수집 중엔 안 쓴다)
  - 쿼리: **`get_dataset(experimenter, nodes=None, include_target=True, method=None, include_fold=False, include_row=False)`** — experimenter가 필수 인자. 뒤의 둘은 마지막에 `fold`(outer 번호)/`row`(원본 데이터의 행 위치) 컬럼을 붙이고, 같은 이름의 컬럼이 이미 있으면 `ValueError`. fold 안의 행 순서는 `get_split(fold)['test']`와 같다. 저장된 outer가 그 experimenter의 `0..get_n_splits()-1`과 다르면 `ValueError`(일부 outer만 있는 것도 여기서 걸린다). `has_node`는 outer가 하나라도 있으면 참

- **ModelAttrCollector** (`_model_attr.py`): 모델 속성 수집 (feature_importances 등)
  - `result_key`, `adapter`(default=None, `get_adapter(connector.processor)`로 자동 설정), `params`
  - `_is_mergeable()`: self.adapter에서 직접 판단
  - 저장: `{path}/{node}/{outer_idx}.pkl`(inner 리스트) — outer마다 바로 쓰고 메모리 캐시는 없다. 그래서 일부 outer만 있어도 세션 안팎에서 같은 답을 한다
  - 쿼리: `get_attr(node, idx)`(저장된 outer 순서의 리스트, `idx`는 그 리스트의 위치), `get_attrs(nodes)`, `get_attrs_agg(node, agg_inner, agg_outer)`

- **SHAPCollector** (`_shap.py`): SHAP value 수집 및 분석
  - `explainer_cls`(default=shap.TreeExplainer), `data_filter`(DataFilter 인스턴스)
  - train에만 필터 적용 → SHAP 계산 → raw output 저장. valid는 계산하지 않는다 — 분석 메소드가 전부 `'train'`만 읽어서 explainer 호출 하나가 통째로 버려졌다
  - 결과: `results[node][(idx, inner_idx)] = {'train', 'train_index', 'columns'}`
  - 분석: `get_feature_importance(node, idx)` → inner fold별 `pd.Series` 리스트
  - 분석: `get_feature_importance_agg(node, agg_inner='mean', agg_outer='mean')` → agg_inner=None이면 MultiIndex, agg_outer=None이면 DataFrame, 둘 다 설정이면 Series
  - SHAP 3D array(multiclass) 지원: `(n_samples, n_features, n_classes)` → class축 평균 후 처리

- **OutputCollector** (`_output.py`): output_train/output_valid 원본 저장
  - `output_var`, `include_train`
  - 파일 저장: `{path}/{node}/{idx}_{inner_idx}.pkl`
  - 쿼리: `get_output(node, idx, inner_idx)`, `get_outputs(node)`

- **ProcessCollector** (`_process.py`): 외부(테스트) 데이터에 대한 예측 수집
  - `__init__(name, connector, ext_data, output_var=None, method='mean')` — `data_param = 'ext_data'`라 등록 params엔 데이터셋 이름을 쓰고(`params={'ext_data': 'test'}`), 생성자는 레지스트리가 `DataStore`에서 꺼낸 데이터를 받는다
  - `collect`: `context['output_ext']`에서 결과 추출 → `output_var`로 컬럼 필터
  - **`ext_key`**: 인스턴스마다 새로 만드는 랜덤 id. 외부 데이터의 노드 출력은 `TrainDataFlow.get_ext(edges, ext_key, data)`로 fold 자신의 split과 같은 캐시 경로를 타고 typ `('ext', ext_key)`로 캐싱된다 — Trial × fold마다 조상 체인을 다시 안 돌린다. 이름이 아니라 인스턴스 id인 이유: `exist='replace'`로 다른 데이터 버전에 재등록하면 같은 이름이 다른 데이터를 가리키는데, 재등록은 새 인스턴스라 옛 항목에 닿을 수 없다
  - inner fold 결과는 `method`(mean/mode/simple)로 outer fold별 집계, 파일 저장: `{path}/{node}/{idx}.pkl`
  - 쿼리: `get_output(nodes=None, agg='mean')` — nodes 필터(None/list/regex) + outer fold 집계 후 column-wise concat 반환
  - `ext_data`는 데이터 또는 인자 없는 로더 — `get_ext_data()`가 처음 불릴 때 읽어 `_ext_data`에 두고 로더는 버린다. `_data_cls`도 거기서 나오는 property. Connector가 아무 Trial에도 안 맞으면 끝까지 안 읽힌다
  - `_ext_data`/`_ext_source`는 pickle에서 빠진다(워커로 보낼 때) — 워커엔 부모가 준비한 `output_ext` 입력이 job 메시지로 간다

### 분석기 (`analysis/` 패키지)
**Collector는 실행 중에 fold별 원본을 남기고, 분석기는 끝난 뒤 그걸 읽어 요약·비교한다.** 읽기 전용이라 등록도 저장도 없다.
Collector가 요약하지 않는 이유: 저장된 fold만 보여서 빠진 fold를 모른 채 평균을 낸다. 전체 fold 구성과 Trial 정의까지 보는 자리가 필요하다.
Stacking/ProcessCollector의 합치기는 요약이 아니라 메타 모델 입력 조립/앙상블이라 Collector에 있다.

- **`Project.analysis`** (`ProjectAnalysis`, `_entry.py`): 이름을 객체로 바꾸는 얇은 입구. `metric(experimenter, collector)`가 부를 때마다 새 `MetricAnalyzer`를 만든다
- **`MetricAnalyzer(experimenter, collector)`** (`_metric.py`): Experimenter 또는 `ExperimenterRecords` + Collector 이름을 받는다(입구는 후자를 넘긴다) → Project 없이 연 Experimenter에서도 쓴다. `MetricCollector`가 아니면 `TypeError`, 미등록이면 `KeyError`
  - `folds(trials=None)` / `summary(trials=None, inner='mean', outer='mean')` — `trials`는 이름 하나 또는 리스트(정규식 아님)
  - **`compare(base, trials=None, split='test', ascending=False)`**: 기준 Trial과 outer fold별 비교(inner는 먼저 평균) — 점수 + `compare_folds`의 세 컬럼 + `missing_folds`. 빠진 fold가 있는 Trial은 차이를 비우고 맨 아래, 기준에 빠진 fold가 있으면 `ValueError`
  - `leaderboard(params=True)`: 나온 Trial 중 **같은 processor끼리** 값이 다른 params를 `param:{이름}` 컬럼으로 붙인다(`compare_specs`). 다른 processor의 Trial은 자기가 지정한 값만 보인다
  - **`leaderboard(trials=None, sort='test', ascending=False, include_std=False, params=False)`**: 점수 + `missing_folds` + Trial 정의(`processor`/`desc`/`tag`/`pipeline_version`) + `data_version`(`collect_hist`에서) + `reproducible`(미수행이면 NA). **빠진 fold가 있는 Trial은 정렬 방향과 무관하게 항상 아래** — 적은 fold의 평균은 비교 대상이 아니라서. 지정한 이름은 점수가 없어도 나오고, 모르는 이름은 `KeyError`. metric의 좋은 방향은 알 수 없으므로 `ascending`으로 받는다
  - Experimenter 하나씩만 — split이 다르면 점수를 비교할 수 없다
- **`agg_folds(folds, inner='mean', outer='mean')`** (`_folds.py`): inner 먼저, 그다음 outer. `None`이면 그 단계를 접지 않는다(inner만 `None`은 `ValueError`)
- **`StackingAnalyzer(experimenter, collector)`** (`_stacking.py`, 입구는 `Project.analysis.stacking`): `StackingCollector`의 out-of-fold 예측으로 블렌드를 채점한다
  - `score(metric, blends, base=None, extra=None, method=None)` — `blends`는 `{이름: 이름 하나 | 리스트(같은 비중) | {예측: 가중치}}`. 결과는 블렌드당 한 행(outer fold별 점수 + `mean`), `base`가 있으면 `compare_folds`의 `diff_mean`/`diff_std`/`folds_higher`가 붙는다. metric의 방향을 모르므로 정렬도 승패 판정도 안 한다
  - metric이 받는 타깃은 한 컬럼이면 1차원 배열, 여러 컬럼이면 `MetricCollector`와 같은 표다
  - 출력 컬럼이 다른 Trial은 거부한다. Collector에 `target`이 있으면 블렌드마다 따로 검사한다 — `y`가 다른 Trial을 나란히 채점할 수는 있고 섞을 수는 없다
  - `extra`는 프로젝트 밖에서 만든 예측 — 원본 데이터의 행 순서로 전 행. 행이 여러 test fold에 들어가는 splitter에선 거부한다(행당 예측 하나로는 out-of-fold일 수 없다). 실제로 out-of-fold인지는 검사할 수 없다
- **`compare_folds(scores, base)`** (`_folds.py`): 행=후보, 열=fold인 점수표를 기준 행과 fold별로 비교
- 공통 기반 클래스는 없다
