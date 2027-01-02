# CLAUDE 동작
니가 구사한 코드는 왠만한 건 다 파악 가능해. 주석은 나중에 한꺼번에 만들꺼야, 만들지마
함수나 메소드 가이드도 나중에 할꺼야.

CLAUDE.md에서 불필요하게 토큰을 낭비 하지 않도록, 작업 내역의 개요를 확인해라
작업 관리는 GitHub Issues로 한다. TODO.md 같은 파일은 만들지 마라.
Git 관련 내용(커밋 메시지, PR, 이슈 코멘트)은 영어로 작성한다.
커밋 메시지에 "Co-Authored-By" 넣지 마라. PR에 "Generated with Claude Code" 같은 광고성 메시지 넣지 마라.

코드 검증은 `tests/`에서 적절한 `.py`를 찾아 테스트 케이스를 추가하여 진행한다. `python -c` 같은 임시 실행은 하지 않는다.

**이 문서는 현재 구조만 기술한다.** 변경 이력·날짜·"예전엔 이랬다"는 적지 않는다 — 그건 git log와 GitHub Issues의 몫이다.
설계 근거(왜 이 모양인가)는 현재 코드를 이해하는 데 필요할 때만 현재형으로 남긴다.

## CLI 버전
- git 2.43.0
- gh 2.45.0

## gh CLI 주의사항
- `gh issue view <num>` 는 Projects Classic 지원 deprecated 경고로 exit code 1 반환 → **반드시 `--json` 플래그 사용**
  - 예: `gh issue view 40 --json title,body,comments`
- `--repo` 플래그 없이도 현재 디렉토리의 remote origin에서 자동 추론됨

# mllabs 모듈 요약

## 아키텍처 개요
```
Project(path, cache_maxsize)         경로·데이터·캐시 소유 + 관리 목록
  ├─ datasets ──DataStore──►          이름별 버전 데이터셋 (data/). Experimenter/Trainer/Collector가 이름+버전으로 바인딩
  ├─ code ──CodeStore──►             직접 만든 클래스·함수의 버전 (code/). 정의에 `project.<이름>.<클래스>`로 쓴다
  ├─ pipeline ──build()──► Pipeline 프로젝트당 하나. 빌더가 워킹카피, build가 publish
  │              draft()──► Pipeline 같은 스냅샷, 등록 안 함 (채택 불가)
  ├─ analysis ──metric(exp, col)──► MetricAnalyzer  수집된 결과를 읽어 요약·비교 (저장 없음)
  │           ──stacking(exp, col)─► StackingAnalyzer  블렌드 채점
  ├─ issues ──Issues──►             가설·결론 기록 (issues/{id}/issue.md). `@kind:name`으로 프로젝트 객체를 가리킴
  ├─ findings ──Findings──►         알아낸 것 (findings/{id}.md). 방향을 정할 때와 콘텐츠를 쓸 때 본다
  ├─ content ──Content──►           글과 코드로 된 문서 하나 ({폴더 이름}_content/). 절·블록 단위로 읽고 고친다
  ├─ artifacts ──Artifacts──►       밖에 내놓는 완성품 (artifacts/{id}/v{n}/). 올리는 일이 publish
  ├─ TrialStore                     Trial 정의 + 실행 이력 (프로젝트 전역 — 결과 비교가 목적)
  ├─ ProjectStore                   이름 목록만 (experimenters / trainers)
  ├─ experimenters{name: Experimenter}   CV 실험 (exp/{name}/) — Trial을 평가
  │    ├─ ExperimenterStore         meta + splitter + pipeline.pkl (이 Experimenter만)
  │    └─ Collectors(datastore=) ──CollectorStore──► Collector 정의(entity 행 + params TEXT + data_version) → 재조립
  │         └─ CollectHist          수집 이력 (이 Experimenter만)
  └─ trainers{name: Trainer}        전체 데이터 학습 (trainers/{name}/) — Predictor를 학습
       ├─ TrainerStore              meta + splits + pipeline.pkl (이 Trainer만)
       ├─ PredictorStore            Predictor 정의 (이 Trainer만 — 비교할 일이 없어서)
       └─ to_inferencer() ──► Inferencer
```
**경계**: Experimenter/Trainer 하나에 대한 것(splitter, 채택한 Pipeline, 아티팩트/이력, Collector,
학습할 Predictor)은 전부 그 디렉토리 안 → **어느 쪽이든 Project 없이 열 수 있다**
(`Experimenter.load_experimenter(path, datastore)` / `Trainer.load_trainer(path, datastore)`).

**예외는 데이터셋과 프로젝트의 코드다** — 프로젝트의 코드를 쓰는 것은 `code=CodeStore(...)`도 받아야 열린다. 데이터는 자기 디렉토리에 없고 `DataStore`에 있다. 디렉토리에는
어느 데이터셋의 몇 번 버전인지(`data_name`/`data_version`)만 남고, 열 때 `DataStore`를 주입받아 그걸 꺼낸다.
그래서 프로젝트에 무엇이 있냐를 묻는 데 데이터프레임을 들고 오지 않아도 된다(`Project.data_bindings()`는 meta만 읽음).

- **Project** (`_project.py`): 디렉토리 레이아웃 + 데이터셋 + `pipeline`/`TrialStore`/`ProjectStore`/`cache`, 그리고 자기가 내준 Experimenter/Trainer를 이름으로 들고 있음(같은 이름은 같은 객체). 별도 `save()`는 없다 — 각 컴포넌트가 이미 write-through
- **PipelineBuilder / Pipeline** (`_pipeline.py`): 가변 빌더 + `build()`가 만드는 불변 **노드 전용** 그래프
- **Trial / GridTrials / ListTrials** (`_trial.py`): 평가할 구성 하나 / 그 구성들을 만들어내는 생성기 둘. Pipeline 밖에 있음
- **TrialStore** (`_trial_store.py`): `trials`(정의) + `experiment_hist`(fold별 실행 이력). 저작은 `Project.set_trial`, 실행은 `Experimenter.exp`가 **이름으로** 꺼내 씀
- **Predictor** (`_predictor.py`): Trainer가 학습하는 끝지점 출력 노드. Trial과 같은 실행 정의 + 출처(`src_trial`/`src_experimenter`)
- **PredictorStore** (`_predictor_store.py`): `predictors`(정의) 하나뿐 — fold별 이력은 Trainer의 두 번째 `NodeStore`가 가짐
- **ProjectStore** (`_project_store.py`): `experimenters`/`trainers` **이름 목록만** + 이름 붙인 컬럼 목록(`vars`)
- **Runs** (`_runs.py`): `Project`가 관리하는 Experimenter/Trainer의 레지스트리 — 만들기(`set`, `exist` 처리), 열기(`all`/`current`), 기록 조회(`records`), 삭제(`remove`). `Experimenters`와 `Trainers`는 폴더 이름, store, 클래스처럼 서로 다른 것만 정한다
- **ExperimenterStore / TrainerStore** (`_directory_store.py`): Experimenter/Trainer 하나 전용 상태(meta + splitter BLOB + `pipeline.pkl`)
- **Experimenter** (`_experimenter.py`): CV 실험 실행/관리. 생성자=신규, 복원=`load_experimenter()`
- **Trainer** (`_trainer.py`): 학습 실행/관리 (split 기반). 생성자=신규, 복원=`load_trainer()`, 학습 대상은 `train(predictors)`로 직접 전달
- **Runner** (`_runner.py`): Experimenter와 Trainer의 공통 부모 — 데이터 연결(`_bind`), 노드 job 만들기(`_make_node_jobs`), 단일/멀티 실행 선택(`_run_jobs`), 데이터 버전 비교의 공통 부분(`_data_change`). 상속하는 쪽은 `STORE`와 `_flows`(모든 fold의 `TrainDataFlow`)를 정한다
- **Inferencer** (`_inferencer.py`): 학습된 processor를 새 데이터에 적용
- **NodeStore** (`_store.py`): Experimenter/Trainer 하나당 하나 — 노드 아티팩트(obj.pkl/result.pkl) + 실행 이력(`node_hist`) 둘 다 소유
- **DataFlow / TrainDataFlow** (`_flow.py`): fold별 데이터 흐름 및 노드 빌드 (NodeStore를 컴포지션으로 보유, outer_idx/inner_idx도 보유)
- **_executor.py**: `_execute_single`(단일 프로세스) + `_execute_multi`(멀티 워커) — 노드/Trial/Predictor 공용. `store`(그 job 종류의 기록을 소유한 store)와 `chained`(job들이 서로 먹이는가)로 갈림

## Node/Trial 상태 모델

### 3-State
`init → built` / `init → error → (reset) → init`

| 상태 | Disk | 설명 |
|------|------|------|
| **init** | - | 정의만 된 상태 |
| **built** | O | 빌드 완료, 결과 추출 가능 |
| **error** | info only | 실행 중 에러 발생, 내역 보존 |

Disk 칸은 **노드** 얘기다 — Trial과 Predictor는 아래 참조. 아티팩트를 지우는 쪽(`reset_nodes`, 버전 채택, 데이터 이동)은 그 노드의 `'error'` 이력도 지운다 — 안 그러면 고치거나 없앤 노드의 옛 에러가 계속 나온다

**Predictor의 상태 이름은 다르다**: `init`(등록됐고 아직 안 끝난 split이 있음) / `trained`(전 split built — `to_inferencer()`가 실을 수 있는 것) / `error`(한 fold라도 실패면 에러). 따로 저장하지 않고 아티팩트와 이력에서 매번 구한다(`node_states`)

- 중간 상태(finalize)는 없다. 아티팩트를 없애는 방법은 `reset_nodes()`(완전 삭제, `init`으로 복귀) 하나뿐
- **Experimenter엔 상태 게이트가 없다** — `open`/`close`/`status` 개념 자체가 없고 `build()`/`exp()`는 언제나 호출 가능
- **Trial은 아티팩트를 안 남긴다** — 위 표에서 Trial에 해당하는 Disk 칸은 항상 비어 있다. 평가받는 후보라서 남길 가치가 있는 건 모델이 아니라 결과이고, 그 결과는 `experiment_hist`(+ Collector가 모은 데이터)에 있다. 그래서 Trial엔 `built`/`init` 구분이 디스크에 없고, `reset_nodes()`가 지울 것도 없으며, 재실행 수단은 `TrialStore.remove_hist(...)` 하나뿐 ("Staleness" 섹션)

## 핵심 클래스

### Node 역할
- **DataSource** (`_DataSourceNode`, key=`None`): 원본 데이터 스키마 및 target 정의
- **노드**: 전처리/변환 (TransformProcessor). **Pipeline에 담기는 유일한 종류** — 그래서 별도 명칭 없이 그냥 "노드"
- **Trial**: 모델링/예측 (PredictProcessor). Pipeline 밖, Experimenter 쪽 — `_trial.py`
- **Predictor**: 같은 자리(끝지점 출력)의 Trainer 쪽 대응물 — `_predictor.py`. Trial과 **일부러 별도 클래스**(아래 "Predictor" 섹션)

### PipelineBuilder / Pipeline 분리 (`_pipeline.py`)
```
PipelineBuilder  — 가변. grps 계층, SQLite(pipeline.db), set_grp/set_node
  ├─ .build() ──► Pipeline  — 불변 스냅샷. grp 상속 해소 완료, 순수 데이터. 등록됨(published)
  └─ .draft() ──► Pipeline  — 같은 스냅샷, 등록 안 함. 보기용이라 채택 불가
```
- **Experimenter/Trainer/Inferencer는 `Pipeline`만 보유** — builder를 넘기면 `TypeError`(`_common.require_built_pipeline`). builder를 나중에 수정해도 진행 중인 실행에 새어 들어가지 않음
- **Pipeline은 노드 전용** — `role` 개념이 코드 어디에도 없다. 노드와 Trial을 구분하는 필드 자체가 없고, 구분이 필요한 자리도 없음(Collector는 Trial job에만 붙는다)
- grp는 build를 넘어가지 않음 — 원래 그룹명은 표시용 `label`로만 남음 (`_BuiltNode.label`에만 있고 `ProcessorSpec`엔 `grp`/`label` 둘 다 없음)
- 노드에 `tag` 없음 (Trial 쪽에만 있음)

#### PipelineBuilder
- `VAR_TYPES = frozenset({'numerical', 'ordinal', 'nominal', 'text', 'binary', 'datetime'})`
- 정의 비교는 전부 `same_value(a, b)`(`_serialize.py`)다 — 노드/그룹의 `diff`, `ProcessorSpec.__eq__`, `TrialGroup.__eq__`. `==`와 다른 점은 둘: 타입까지 같아야 같고(sklearn의 `max_features=1`과 `1.0`은 다른 뜻), NaN끼리는 같다(안 그러면 build마다 새 버전이 생긴다)
- `nodes`: `{name: _PipelineNode}` (`None` → `_DataSourceNode`), `grps`: `{name: _PipelineGroup}` (`'__datasource__'` 항상 존재)
- `datasource`: `nodes[None]` 반환 property
- `set_datasource(schema, targets=None)`: DataSource 스키마/target 설정
- `set_grp(exist='diff'|'skip'|'error'|'replace')`, `set_node(exist=...)`, `rename_grp`, `remove_grp`, `remove_node`
  - `role`/`tag` 파라미터 없음
  - **`processor`/`adapter`/`params` 스펙 검증** (`_validate_processor`/`_validate_adapter`/`_validate_params`) — 산 객체를 넘기면 `TypeError`. "Lazy resolution" 섹션 참조
- `build()` → `Pipeline`(published, 버전 발급 — db 없으면 `ValueError`) / `draft()` → 같은 스냅샷을 등록 없이(`version=None, status='draft'`). `build()`가 `draft()`를 부른 뒤 번호를 준다
- `get_node_names(query)`, `get_node_spec(name)`, `_find_descendants(name)`
- **db가 곧 그래프다** — 빌더는 정의를 하나도 들고 있지 않고, 메소드마다 필요한 행만 조회하고 쓴다. 노드/그룹 하나는 한 행, 상속은 부모 그룹 행들(`_read_chain`), 하위 그룹·소속 노드는 `WHERE`, 하위 노드·순환 검사는 재귀 쿼리. **전체를 읽는 건 결과가 전체인 것뿐**(`_Graph`): `build`/`draft`, `desc_*`, `nodes`/`grps`의 `items()`/`values()`
  - SQL은 전부 `DefinitionSession`(`_pipeline_store.py`)에 있고 평범한 dict를 준다. `store.session(write=)`이 트랜잭션 하나 — 중첩 호출은 바깥 것에 합류하므로 검사와 저장이 같은 상태를 보고, 예외면 롤백된다. 메모리 상태를 되돌리는 코드가 없는 이유다
  - **`refs(node, src)`**: 누가 누구를 읽나(`src` NULL = DataSource). 참조는 edges DSL 안에 있고 그룹에서 상속되기도 해서 SQL만으로는 역방향을 못 찾는다. `set_node`는 그 노드, `set_grp`는 아래 노드 전부의 행을 정의와 같은 트랜잭션에서 고친다(`_save_refs`). 없는 노드를 읽게 되는 정의는 여기서 거부
  - `nodes`/`grps`는 조회용 뷰(`_Definitions`, `Mapping`)다. `p.nodes['std']`는 한 행을 읽고, 받은 객체를 고쳐도 저장되지 않는다
  - path가 없으면(`PipelineBuilder()`, `copy()`) SQLite `:memory:` — 코드 경로가 하나다
- **`serial` 없음** — 정의 변경을 표시하는 전역 신호를 두지 않는다. staleness는 `Pipeline.diff_from`의 값 비교, 버전은 `PipelineStore`의 단순 `max+1` 카운터가 담당(해시/dedup 없음)
- `copy()`, `copy_nodes(node_names)` — 선택적 복사 (builder→builder)
- `desc_pipeline(max_depth, direction)`, `desc_node(node_name, direction, show_params)`: Mermaid 다이어그램 — grp 계층이 필요하므로 **builder 전용**
- **노드 비교 메소드는 없다** — `compare_nodes`가 있었지만, 모델이 `role='head'` 노드였던 시절(#123 이전)에나 유의미했던 도구였다. 지금 비교할 가치가 있는 건 전처리 노드가 아니라 Trial이라, `compare_specs`(아래 "compare_specs" 섹션)를 `{t.name: t.get_spec() for t in trials}`로 직접 부르면 된다 — Pipeline 노드를 비교하고 싶으면 `{n: pipeline.get_node_spec(n) for n in names}`로 같은 함수를 쓸 수 있어 wrapper가 따로 필요 없다

#### Pipeline (빌드 결과)
- `nodes`: `{name: _BuiltNode}` — `None` 키는 `_BuiltDataSource` (builder와 동일한 관례)
- `_BuiltNode` 속성(`__slots__`): `name`, `label`, `processor`, `edges`, `method`, `adapter`, `params`, `desc`, `output_edges`
- `pipeline_id`(builder 신원) / `build_id`(빌드 호출마다 새 UUID) / `version`(`int | None`) / `status`(`'draft'`/`'published'` — 이 둘뿐) — `build()`가 published로, `draft()`가 draft로 낸다("Pipeline 버전" 섹션). 강등이 없어서 published라고 적힌 pkl은 영원히 published다
- `get_node(name)`, `get_node_spec(name)`(ProcessorSpec — 노드 전용, DataSource는 `pipeline.datasource`로), `get_node_names(query=None)`
- `topo_order()`: DataSource에서 내려오는 깊이순 노드명 (DataSource 제외) — 빌드 시 1회 계산해 캐시
- `descendants(name)`, `check_data_compatibility(data)`
- `diff_from(old)` → `set[str]`: "Staleness" 섹션 참조
- **불변성의 한계**: `params`/`edges`는 shallow copy — 중첩 값은 builder와 공유. "수정하지 않는다"는 관례로 지킴

#### 내부 노드 클래스
- **`_DataSourceNode`** (`_PipelineNode` 서브클래스):
  - `schema`: `{col: var_type}` — var_type은 VAR_TYPES 중 하나
  - `targets`: `list[str]` — 타겟 컬럼 목록 (타입과 별도)
  - `get_attrs(grps=None)`: `name`/`grp`/`schema`/`targets` **dict** 반환 — DataSource는 실행 대상이 아니라 만들 Processor가 없어서 `get_spec`을 오버라이드하지 않는다(같은 이름의 다형 메소드가 서로 다른 모양을 반환하는 걸 피하려고 이름을 분리)

- **`_PipelineGroup`**: 노드 그룹 — builder 내부 전용
  - 속성: `name`, `processor`, `edges`, `method`, `parent`, `adapter`, `params`, `desc`
  - `children`: 자식 그룹명 리스트, `nodes`: 소속 노드명 리스트
  - `get_attrs(grps)`: 상위 그룹 속성 병합하여 **dict** 반환 (`desc`는 상속 안 됨) — 그룹은 실행 단위가 아니라 상속 해소용이라 `ProcessorSpec`이 아님
  - `diff(processor, edges, method, parent, adapter, params)`: 달라진 필드명 리스트 반환 (`desc` 제외 → desc-only 변경은 rebuild 미유발)

- **`_PipelineNode`**: 개별 노드 — builder 내부 전용
  - 속성: `name`, `grp`, `processor`, `edges`, `method`, `adapter`, `params`, `desc`
  - `output_edges`: 이 노드를 입력으로 사용하는 노드명 리스트
  - `get_spec(grps)`: 그룹 속성과 노드 속성을 병합해 `ProcessorSpec` 반환 — `grps`는 부모 사슬만 있으면 된다
  - `diff(grp, processor, edges, method, adapter, params)`: 달라진 필드명 리스트 반환 (`desc` 제외)
  - `set_grp`/`set_node`: `desc` 파라미터 수락; exist='diff' skip 경로에서도 준 `desc`는 업데이트되고, 안 주면 저장된 것이 남는다
  - 노드 이름은 `[A-Za-z_][A-Za-z0-9_]*`이고 `__`는 못 쓴다 — edges가 `name:(...)`로 가리킬 수 있는 이름이 이것뿐이라서. Trial/Predictor/Experimenter/Trainer/Collector/데이터셋 이름은 `[a-z][a-z0-9_]*`, 100자까지다(`_common.check_name`) — 폴더 이름으로 쓰이는데 대소문자를 구분하지 않는 파일시스템이 있어서 소문자만 받고, 바꿔 주지 않고 거부한다
  - `set_grp`도 아래 노드 하나하나가 processor/method/edges를 갖추는지 확인한다(`_require_whole`, `set_node`와 공용)

- **ColSelector** (`_pipeline.py`): processor params(예: `cat_features`, `cat_cols`)에 쓰는 지연(lazy) 컬럼 선택자
  - `__init__(dsl_string='*')` — DSL 문자열 하나만 보유(정의 시점엔 데이터 불필요, `edges[key]`와 동일한 원칙)
  - **params에는 인스턴스가 아니라 ref-dict로 지정**: `{"__ref__": "mllabs.ColSelector", "__params__": {"dsl_string": "*@categorical"}}` (인스턴스는 `set_grp`/`set_node`가 `TypeError`로 거부)
  - `_node_processor`가 Processor 생성 시 `resolve_ref_values()`로 인스턴스화하고, fit 시점에 `_resolve_col_selectors`가 `eval_expr(parse(v.dsl_string), data)`로 컬럼 확정

### ProcessorSpec (`_pipeline.py`)
**노드/Trial/Predictor가 공통으로 resolve되는 단 하나의 실행 단위 표현.** 필드는 정확히 6개:
`name`, `processor`, `edges`, `method`, `adapter`, `params` (`__slots__`, immutable 취급, 값 기반 `__eq__`)

- 이 중 **5개(`name`/`processor`/`method`/`adapter`/`params`)가 Processor 생성자 인자 그대로** — `_node_processor.py`의 `TransformProcessor`/`PredictProcessor`가 받는 것과 1:1
- **`edges`는 Processor한테 안 넘어감** — flow가 "무엇을 먹일지" 정하는 입력 배선이고, 실행 시점에 실제 데이터에 대해서만 lazily 컬럼으로 확정됨. 이름이 `ProcessorAttr`가 아니라 `ProcessorSpec`인 이유("아직 resolve 안 된 선언")
- **표시 전용 필드는 일부러 뺌** — 노드의 `label`(원래 grp명), Trial의 `desc`/`tag`. 전부 원본 객체에서 직접 꺼낼 수 있음
- 만드는 쪽: `_BuiltNode.get_spec()`, `_PipelineNode.get_spec(grps)`, `Trial.get_spec()`, `Predictor.get_spec()`
- 쓰는 쪽: `Job.spec` → `_process()`(Processor 생성) / `_definition_of()`(staleness·info) / flow의 입력 준비 / `Connector.match(spec)` / `_describer` / `Inferencer.node_specs`
- **DataSource는 여기 안 들어감** — `_DataSourceNode.get_attrs()`/`_BuiltDataSource.get_attrs()`가 `name`/`grp`/`schema`/`targets` **dict**를 반환. 접근은 `pipeline.datasource` / `builder.datasource`
- `_PipelineGroup.get_attrs(grps)`도 dict — 그룹은 실행 단위가 아니라 상속 해소 중간 단계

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

### compare_specs (`_describer.py`)
여러 `ProcessorSpec`의 공통점/차이점을 분석하는 도구. `{name: spec}`을 받는다 — Trial이면
`{t.name: t.get_spec() for t in trials}`, Pipeline 노드면 `{n: pipeline.get_node_spec(n) for n in names}`.
`compare_nodes`(Pipeline 전용, 모델이 아직 `role='head'` 노드였던 #123 이전 유물)를 대체했다 — **wrapper 없이 하나로 통일**.

- `processor`로 그룹핑 후, 그룹마다 `{'common': {...}, 'diff': {...}}` 반환
- **`method`/`adapter`는 이진(binary)이다** — 그룹 전원이 같으면 `common`에, 하나라도 다르면 `diff`에 `pd.Series`(이름 keyed)로 — **둘 중 정확히 하나에만** 나타난다(둘 다도, 둘 다 아닌 것도 없음)
- **`params`는 key 단위로 갈린다** — 전원 값이 같은 key는 `common['params']`로, 하나라도 다르면 그 key가 `diff['params']`(DataFrame, index=name)의 컬럼이 되어 각자의 값을 담는다
- **`edges`는 `(edge key, source-node segment)` 단위로 갈리는데, DSL 문자열을 원자 단위로 비교한다** — 개별 컬럼명으로 분해하지 않는다. 같은 pipeline_version 안에서는 DSL 문자열이 같으면 반드시 같은 변수셋을 가리키므로(구조가 고정돼 있어서) 문자열 동등비교로 충분하고, `{a,b}`처럼 세트 리터럴로 뭉쳐 쓰면 부분 겹침은 안 잡힌다(`{a} + {b}`처럼 `+`로 쪼개 써야 개별 단위로 잡힌다) — 이건 단순함을 위해 받아들인 근사치다. segment가 그룹 전원 동일하면 `common['edges'][key][source]`(변수 리스트)로 통째로 가고 `diff`엔 컬럼 자체가 안 생긴다; 일부만 겹치면 교집합이 `common`에, 각자의 나머지(교집합을 뺀 것)가 `diff['edges']`(DataFrame, MultiIndex 컬럼 `(key, source)`)에 들어간다
- `params`/`edges`는 `common`/`diff` 양쪽에 **항상 존재**한다(값이 비어있을 수는 있어도 key 자체는 안 빠짐) — `method`/`adapter`처럼 "둘 중 하나에만" 나타나는 게 아니라서, 호출부가 매번 존재 여부를 체크할 필요가 없다

### Project (`_project.py`)
디렉토리 레이아웃 + **데이터셋** + 프로젝트 전역인 것 소유, 그리고 **자기가 내준 것을 들고 있음**.
`set_experimenter()`/`set_trainer()`가 하는 일:
1. 경로(`exp_path`/`trainer_path`)와 `cache`, `datasets` 제공
2. `ProjectStore`에 이름 등록 + 자기 레지스트리에 객체 보관
3. `pipeline_version`을 `load_pipeline()`으로 `Pipeline` 객체로 바꿔 채택시킴

**모든 컴포넌트가 단독 동작 가능**한 건 그대로 — 데이터는 `DataStore`에 있고 각자는 이름+버전만 들고 있어서,
"프로젝트에 뭐가 있나"를 데이터 없이 물을 수 있다.

- `Project(path, cache_maxsize=4GB)` — `DataCache`를 소유하고 모든 Experimenter/Trainer가 공유
- **`datasets`**: `DataStore`(`{path}/data/`, "DataStore" 섹션). 데이터를 넣는 건 `project.datasets.set(name, df)` — 프로젝트가 데이터를 직접 들고 있지 않는다
- **`data_bindings()`** → `{(kind, name): (data_name, data_version)}`: 관리 중인 것들이 어느 데이터셋의 몇 번 버전에 묶여 있나. `kind`는 `'experimenter'`/`'trainer'`/`'collector'`이고, collector의 `name`은 `(experimenter, collector)` 튜플(Collector 레지스트리가 Experimenter별이라). 한 dict에 모아서 `remove_data_version`이 한 곳만 본다. 객체를 열지 않고 meta와 정의 행만 읽는다(`Collectors.stored_data_bindings(path)`)
- **`remove_data_version(name, version)`**: 어딘가에 바인딩된 버전이면 `ValueError`, 아니면 `datasets.remove_version`(최신 거부는 그쪽 몫). 누가 그 버전을 쓰는지를 아는 자리가 여기라서 판정이 여기 있다
- **`update_data(experimenters=True, trainers=False, dry_run=False)`**: 관리 중인 것들을 각자 데이터셋의 최신 버전으로 옮기고 영향을 보고 — `publish_pipeline`의 데이터판. "데이터 버전 이동" 섹션 참조
- 경로: `pipeline_path`(property), `exp_path(name)`, `trainer_path(name)` — **collector 경로 없음**(레지스트리는 Experimenter 소유), **inferencer 경로도 없음**(아래 "Inferencer는 프로젝트 밖")
- **레지스트리**: `experimenters`/`trainers` — `{name: 객체}`. 접근할 때마다 `list_*()`를 훑어 **아직 안 들고 있는 이름만** 연다(`datasets`를 주입해서 — 각자 저장된 이름+버전을 꺼냄). `list_experimenters()`/`list_trainers()`는 이름만 답하는 싼 질문이라 별개로 남는다
  - 폴더가 사라진 것은 `list_*()`에서 빠지고(`Runs.present`) `status()['missing']`에 참조로 나온다. 색인(`Runs.names`)에는 남아 있어서 `remove_*`로 지운다
  - **`set_*`가 만든 객체가 곧 레지스트리가 돌려주는 객체다** — "안 들고 있는 것만 연다"의 요점이 이것. 한 디렉토리에 살아있는 인스턴스가 둘이면 각자 자기 Collectors와 노드 캐시를 들고 있어서, 노드 모델과 출력 캐시는 다른 쪽이 다시 만들어도 옛것이 남는다
  - 그래서 "다 훑었나" 플래그가 없다 — dict는 **내가 든 것** 하나만 뜻한다. 접근할 때 색인에서 빠진 이름은 버리고, 든 것이 옛것인지는 보지 않는다(다음 작업이 시작할 때 본다 — "작업 lock" 섹션)
  - **기록만 필요한 조회는 Experimenter/Trainer를 열지 않는다**(`_experimenter_records`/`_trainer_records`, "기록 조회" 섹션) — `status`/`pending_trials`/`mismatched_trials`/`stale_nodes`/`uncollected_trials`/`collect_errors`/`analysis.metric`. 매번 디스크에서 새로 읽으므로 든 것이 옛것인지도 상관없다
  - 객체나 데이터가 필요한 조회(`get_collector`/`analysis.stacking`/`dry_run`)는 든 것이 옛것이면 새로 열어서 답한다(`Runs.current`). 새로 연 것은 보관하지 않고, 든 객체도 바꾸지 않는다
- **`set_experimenter(name, data, data_version=None, pipeline_version=None, exist='error', **kw)` / `set_trainer(...)`**: get-or-create. `exist`는 `set_collector`와 같은 세 모드 — `'error'`(기본, 이미 있으면 `ValueError`), `'skip'`(있으면 그대로 반환), `'replace'`(지우고 무조건 새로 만듦). **`'diff'` 모드는 없다** — `set_grp`/`set_node`의 `'diff'`는 필드 단위 in-place 갱신이라 값싸지만, 여기서 "재생성"은 split 재계산 + provenance 리셋이라(#128) 결과가 같은지 미리 알아보는 것 자체가 다시 만드는 것만큼 비싸다. `sp`/`sp_v`도 ref-spec이 아니라 산 객체라 `==` 비교를 신뢰할 수 없어서 필드 diff가 애초에 성립 안 함
  - `exist='error'`가 기본인 이유는 옛 `add_*`와 호출부 하위호환을 맞추기 위해서가 아니라, 실수로 덮어쓰는 사고를 막는 게 여전히 맞는 기본값이라서다 — `'skip'`/`'replace'`는 명시적 opt-in
  - `'skip'`은 이 프로젝트가 관리하는 이름일 때만 기존 것을 반환한다. 디렉토리는 있는데 색인엔 없는 경우(`stored_at`은 참, `managed`엔 없음)는 "돌려줄 기존 것"이 뭔지 답할 수 없어 그대로 `ValueError` — `'error'`/`'replace'`는 두 경우 다 처리(전자는 거부, 후자는 둘 다 지움)
  - **실패하면 아무것도 안 바뀐다** — 같은 부모 폴더의 임시 디렉토리에 Pipeline 채택까지 끝낸 뒤, 기존 것을 지우고 이름을 바꿔 넣고 다시 연다. 그래서 만드는 도중 에러가 나도 `'replace'`가 기존 것을 잃지 않는다
  - **`data`는 필수, 기본값 없음** — `datasets`에 등록된 이름. `data_version=None`이면 생성 시점의 최신. 어느 데이터셋을 쓰는지는 생성 때 고정되고, 바뀔 수 있는 건 버전뿐이다. 이름이 없으면 `KeyError`
  - **존재 판정이 두 질문이다**: `ProjectStore`가 "이 프로젝트가 무엇을 관리하나"(멤버십), `ExperimenterStore.stored_at`/`TrainerStore.stored_at`이 "그 디렉토리가 이미 찼나"(점유). 색인엔 없는데 디스크엔 있는 건 모순이 아니라 "우리 것은 아니지만 자리는 찼다"는 정확한 사실이고, `exist='error'`는 둘 다 거부한다
  - `pipeline_version` 기본값은 **양쪽 다 최신 published** — 채택 가능한 게 published뿐이라 게이트를 그냥 통과하고, 아직 아무것도 빌드 안 했으면 v0(빈 Pipeline)라 특수 케이스가 없다. 빌더에 편집만 해두고 빌드 안 한 상태로 추가하면 **그 편집은 안 들어간다** — 채택하려면 `build()`가 먼저
- **`remove_experimenter(name)` / `remove_trainer(name)`**: 디렉토리 삭제 + 색인 해제 + 레지스트리에서 제거. **Experimenter는 `experiment_hist` 행까지** 지운다 — 이름이 그 이력의 키라서, 남겨두면 다음에 같은 이름으로 추가한 것이 물려받고 `exp()`가 돌린 적 없는 fold를 건너뛴다. Trial *정의*는 프로젝트 소유라 안 건드림. Trainer는 프로젝트 전역 이력이 없어 디렉토리뿐
  - 디스크 밖에 남는 것: 그 Experimenter/Trainer의 `DataCache` 항목(scope가 랜덤 id라 도달 불가능한 채 LRU에서 밀릴 때까지 남음), 이미 손에 든 파이썬 객체
- **`remove_error_trials(experimenter=None)`**: 에러난 Trial을 전부 찾아 `remove_trial(name)`로 지운다. **검색만 `experimenter`로 좁혀지고 삭제는 안 좁혀진다** — `error_trials`/`pending_trials`처럼 이름을 주면 그 experimenter 이력에서만 에러를 찾지만, 찾은 이름은 언제나 `remove_trial`로 지워서 다른 experimenter의 결과까지 전부 걷어낸다(`remove_trial`이 이미 부분 삭제를 거부하므로 여기서 그 계약을 다시 쪼개지 않는다). 한 experimenter에서 에러났고 다른 experimenter에선 성공한 이름도 지운다 — "범위 안 어딘가에서 에러난 적 있나"를 묻는 것이지 "에러만 났나"가 아니다. 반환은 지운 이름 리스트(`TrialStore.get_hist` 정렬 순서, 알파벳순)
- **Pipeline**: `pipeline` property(프로젝트당 하나인 `PipelineBuilder`, 두 번 물어도 같은 객체). `load_pipeline(version=None)`, `list_pipeline_versions()`, `remove_pipeline_version(version)`. 버전 lifecycle은 아래 "Pipeline 버전" 섹션
- **`publish_pipeline(experimenters=True, trainers=False, dry_run=False)`**: 빌드 + 채택 전파 + 비용 보고. **순서가 존재 이유다** — `set_trial`은 최신 published를 찍고, 채택이 Experimenter에게 대조할 버전을 주고, `exp()`는 스탬프≠채택버전을 거절한다. 빌드만 하고 전파를 안 하면 다음에 저작한 Trial이 아무도 안 든 버전을 달게 되고, 그게 `exp()`에서 거절로 튀어나온다(원인에서 멀리 떨어진 자리). 이 순서는 여러 Experimenter/Trainer에 걸쳐서 **여기 말고 살 데가 없다**
  - **Trainer가 기본 제외인 이유**: 값이 다르다. Experimenter는 다음 `build()`가 다시 만드는 노드 아티팩트를 잃지만, Trainer 채택은 입력이 바뀐 Predictor를 **제거**한다. 작업 흐름도 실험 → 결과 확인 → Trainer 승격 순이라, 실험 중의 publish가 이미 학습된 것에 손댈 이유가 없다
  - 뒤처진 Trainer가 방치되는 게 아니다 — 자기 `pipeline.pkl` 사본과 Predictor의 버전 스탬프를 들고 자기 버전에서 계속 돌고, 어긋나면 `train()`이 거절한다
  - 반환이 버전 번호가 아닌 이유: 채택 후엔 물어볼 대상이 없다(아티팩트가 없고 staleness는 삭제에 소비됨). 노드 리셋(`nodes`)과 Predictor 제거(`removed`)를 **따로** 보고한다 — 같은 손실이 아니므로
  - `dry_run`은 `build()`가 아니라 `draft()`를 쓴다 — 가격을 묻는 행위가 결제가 되면 안 되므로(`stale_nodes`와 같은 이유)
  - **`load_pipeline`은 읽기만 한다** — 버전을 주면 그 번호, 안 주면 최신(`MAX(version)`). 예전엔 인자가 없으면 working copy를 build했는데, 그건 publish라서 "load"라는 이름이 버전을 찍었고 Experimenter 추가도 덩달아 찍었다. 발급은 `build()` 한 곳에만 있다
- `trials`: `TrialStore`, `store`: `ProjectStore`
- **`set_trial(trial)` / `set_trials(trials)`**: Trial 저작 진입점. **실행과 분리된 이유** — Trial은 프로젝트 소유인데 등록이 `Experimenter.exp()`의 부수효과였다. 그래서 실행하지 않고는 프로젝트에 넣을 수 없었고, 한 Experimenter가 다른 Experimenter가 이미 쓴 이름을 조용히 덮을 수 있었다
  - 반환은 **추가·변경된 이름**(`set_trial`은 str 또는 `None`, `set_trials`는 list) — 그대로 다음 `exp()`의 작업 목록이 된다. 저장된 정의와 같으면 변경이 아님(`has()`)
  - **성공 이력이 있는 이름은 얼린다**: `experiment_hist`에 `'built'` fold가 있는데 정의가 다르면 `ValueError`. 이력은 이름으로 키잉되고 Trial은 아티팩트를 안 남기므로, 재정의하면 옛 결과가 그걸 만든 적 없는 정의를 설명하게 된다 — 한 Trial의 기록처럼 보이는 두 개가 됨. 바꾸려면 새 이름이거나 `remove_trial`(결과까지 포기). `'error'`뿐이면 지킬 결과가 없으니 허용
  - **버전을 여기서 찍는다**(`_stamp_version`): `pipeline_version`이 `None`이면 최신 published. 명시하면 그걸 쓰되 **published 목록에 없는 번호면 `ValueError`**(어느 Experimenter에서도 거부되는데 이유가 안 보이므로). 넘긴 `Trial` 객체를 **직접 수정**한다 — 손에 든 것과 저장된 행이 다른 말을 하면 안 되므로
  - 스탬프가 동결과 맞물린다: 파이프라인이 넘어간 뒤 성공 이력 있는 이름을 다시 등록하면 **버전이 달라져서 "변경"으로 잡히고** 그대로 `ValueError`. 옛 결과가 그걸 만든 적 없는 버전을 설명하게 되는 걸 관례가 아니라 기계가 막는다
  - `set_trials`는 **전부 검사한 뒤에 쓴다** — 하나가 얼려 있으면 아무것도 안 바뀐다(절반만 등록되면 반환한 작업 목록이 거짓이 됨). **스탬프가 먼저** 도는 이유는 미스탬프 Trial은 저장된 것과 필드가 하나 달라서, 찍기 전에 비교하면 전부 "변경"으로 나오기 때문
  - 문지기 없는 저수준 경로는 `trials.register()` — 테스트가 재정의 동작을 직접 확인할 때 씀(스탬프도 안 찍히므로 `exp()`가 거부한다. 테스트 헬퍼들이 직접 채워 넣는 이유)
- **`make_trials(name, generator, pipeline_version=None)`**: `generator.combos()`(예: `GridTrials`/`ListTrials`)가 내놓은 각 combo에 `self.trials.next_name(name)`으로 이름을 채번해 `Trial`을 만들고 `self.set_trials(...)`로 등록까지 한 호출로. `pipeline_version`은 배치 전체에 동일 적용(안 주면 combo마다 `set_trial`이 최신 published로 채움). `chain_trial`과 같은 자리 — "채번 + 구성 + 등록"을 한데 묶어서, 스윕을 키워도 이미 등록된 이름은 절대 안 건드린다(매 호출이 항상 새 이름만 만들어내므로)
- **`chain_trial(src_name, name=None, pipeline_version=None, **overrides)`**: 등록된 Trial 하나에서 파생시켜 바로 등록. `self.trials.get_by_name(src_name)`으로 원본을 찾고(없으면 `KeyError`), `name`이 없으면 `self.trials.next_name(src_name)`으로 채운 뒤 `Trial.chain(...)` → `self.set_trial(...)`로 넘긴다 — freeze gate와 버전 스탬핑이 여느 저작과 똑같이 적용됨. 이름 충돌을 막는 별도 로직은 없다: `next_name`이 이미 등록된 걸 피해가지 않고, `set_trial`의 freeze gate가 유일한 안전망(성공 이력 없는 이름끼리 겹치면 조용히 덮어써진다 — 손으로 지은 이름이 겹칠 때와 같은 리스크)
- **`error_trials(experimenter=None)`**: Trial 실행 실패를 fold당 dict 하나로 — `trial_name`/`experimenter`/`outer_idx`/`inner_idx`/`pipeline_version`/`data_version` + 평탄화된 `type`/`message`/`traceback`. `Experimenter.error_nodes`의 Trial판이고 **여기 있는 이유는 이력의 주인이 여기라서**(노드 이력은 Experimenter, Trial 이력은 프로젝트). 깨끗하면 `[]`
- **`status()`**: 프로젝트 현황을 순수 dict로 — `pipeline`(`latest`/`unpublished`), `datasets`(이름별 최신 버전), `experimenters`/`trainers`(이름별 평평한 dict라 `pd.DataFrame(...).T`로 바로 표가 됨). 각 행은 바인딩된 버전과 최신 버전, 노드·Trial·Predictor **개수만** 담는다 — 이름은 아래 목록 메소드들의 몫
  - 조회만 한다: `unpublished`는 `draft()`와 최신 published를 `_same_definition`으로 비교. Experimenter/Trainer를 열지 않는다("기록 조회" 섹션)
  - Trial은 `done`/`error`/`partial`/`not_started`/`mismatched` 중 정확히 하나. `error + partial + not_started` = `pending_trials(name)`, `mismatched` = `mismatched_trials(name)` — 셋 다 `_trial_states()`를 센다
  - `trials_not_reproducible`은 `done` 중 재현 불가인 수, `trials_uncollected`는 `recollect()`가 채울 Trial 수(`_collect_gaps`, 재현 가능한 것만)
  - Trainer의 노드 수는 `train()`이 만들 노드 기준
- **`pending_trials(experimenter=None)`**: 아직 돌려야 할 등록된 Trial 이름 목록
  - **이름을 주면 그 Experimenter의 `exp()`가 실제로 돌릴 것과 정확히 같다** — 에러·미실행·중단을 다 잡고, `exp()`가 거부할 Trial(`Experimenter._refusal`)은 뺀다. fold 판정은 `Experimenter._pending_folds(trial_name)` 하나를 `_make_jobs`와 공유해서 둘이 갈라질 수 없다. 관리하지 않는 이름은 `KeyError`
  - **`None`이면 어디선가 에러났거나 이력이 아예 없는 것만** — Trial이 모든 Experimenter에서 돌아야 하는 건 아니라서 대조할 fold 그리드도 채택 버전도 하나로 정해지지 않는다
- **`mismatched_trials(experimenter)`**: 안 끝났는데 채택 버전과 다르거나 끝난 outer가 재현 불가라서 `pending_trials`에서 빠진 이름 목록. 말없이 빼면 publish 뒤에 남은 작업이 없는 것처럼 보이므로 따로 낸다. 전 fold가 built면 버전이 달라도 안 나온다(돌릴 게 없음)
- **`set_collector(experimenter, name, collector, connector, path=None, params=None, exist='skip')`**: 지정한 Experimenter의 `collectors`(`Collectors.set_collector`)에 그대로 위임하는 얇은 대행 메소드. **소유가 아니다** — Project는 여전히 Collector 레지스트리를 안 갖는다(#136, "Project owns no collector registry" 그대로 유지). `project.experimenters[experimenter].collectors.set_collector(...)`를 손으로 안 써도 되게 해주는 편의일 뿐, `chain_trial`이 `self.trials`를 대신 만져주는 것과 같은 자리
- **`get_collector(experimenter, name)` / `get_collect_hist(experimenter, collector_name=, node_name=, status=, pipeline_version=, data_version=)` / `build(experimenter, ..., os_log=True)` / `exp(experimenter, trials, ..., os_log=True)`**: 같은 자리의 대행 메소드 셋 — 각각 `Experimenter.collectors.get_collector`/`Experimenter.collectors.hist.get_hist`/`Experimenter.build`/`Experimenter.exp`에 인자 그대로 위임. `set_collector`처럼 소유권은 없고 `project.experimenters[experimenter].X(...)`(`get_collect_hist`는 3단: `.collectors.hist.get_hist(...)`)의 반복 접근을 줄여주는 편의일 뿐이라, Experimenter를 여러 개 관리할 때 이름 하나로 조회/빌드/실행을 바로 걸 수 있다. 게이트를 추가하는 게 아니므로 `Experimenter.exp`/`build`가 이미 언제나 호출 가능하다는 성질(상태 게이트 없음)은 그대로 유지
  - **`get_collect_hist`는 `collect_errors`와 다르다** — `collect_errors`는 여러 Experimenter를 팬아웃해 `experimenter` 키를 붙여 합치지만(`status='error'`로 고정), `get_collect_hist`는 이름 하나로 좁혀 `CollectHist.get_hist`가 내놓는 걸 그대로 돌려준다(필터 전부 그대로 통과, `status` 고정 없음). 여러 Experimenter를 가로지르는 질문이 아니라 하나의 이력을 있는 그대로 보고 싶을 때 씀
  - **`os_log`는 `build`/`exp`/`train`에만 있다** (`get_collector`엔 없음) — 실제로 native 라이브러리(TensorFlow/LightGBM/CatBoost/cuDNN 등)가 fd 1/2에 직접 뭔가를 쓸 수 있는 자리는 이 셋뿐이라서. 기본 `True`: `with e.os_log(): e.build(...)`/`e.exp(...)`로 감싸 그 잡음을 콘솔 대신 `{exp_path}/__worker_logs/`로 보낸다. `False`를 주면 감싸지 않고 예전처럼 직접 호출 — 호출자가 이미 `with e.os_log():` 블록 안에서 여러 호출을 묶어 쓰는 경우(`open_os_log`는 이미 열려 있으면 `RuntimeError`) 이 자리에서 쓸 옵션. 대행이 게이트를 만드는 게 아니라 `open_os_log`가 이미 갖고 있던 제약을 그대로 물려받는 것뿐
- **`promote(trainer, trials, experimenter)`**: 평가가 끝난 Trial을 이름으로 받아 `Predictor.from_trial`로 승격하고 그 Trainer의 `predictor_defs`에 **등록만** 한다(학습 안 함 — `train()`이 등록된 것 중 남은 걸 집어간다). 반환은 승격된 이름. **전부 검사한 뒤에 쓴다**
  - 거부: 그 Experimenter에 안 끝난 fold가 있음(`_pending_folds` — 출처가 거짓이 됨) / Trainer 채택 버전과 다름(자동 채택은 기존 Predictor를 제거할 수 있어 안 함) / 같은 이름이 다른 정의로 이미 built(정의만 덮이고 재학습은 스킵돼 저장된 정의와 모델이 어긋남). 같은 정의의 재승격은 학습된 것을 그대로 둔다
- **`train(trainer, predictors=None, n_jobs=1, gpu_id_list=None, logger=None, os_log=True)`**: `Trainer.train` 대행 — `build`/`exp`와 같은 자리
- **`set_vars(name, columns)` / `vars(*names)` / `list_vars()` / `remove_vars(name)`**: 이름 붙인 컬럼 목록. `vars()`는 풀어 쓴 `'{a, b}'` **문자열**을 준다 — edges DSL엔 참조 문법이 없으므로 저장된 정의는 목록이 바뀌어도 그대로다. schema가 있으면 거기 없는 컬럼을 거부
- **`collect_errors(experimenter=None, collectors=None)`**: 수집 실패를 fold당 dict 하나로. 세 번째 에러 읽기이고(노드는 `Experimenter.error_nodes`, Trial은 위 `error_trials`), **유일하게 Experimenter를 거쳐야 읽는다** — Collector 이력은 레지스트리 소유고 레지스트리는 Experimenter별이라, 자기 store가 없어 `Experimenter.collect_errors`에 묻는다
  - 팬아웃하면서 **`experimenter` 키를 얹는다** — `collect_hist`엔 그 컬럼이 일부러 없고(어느 것이냐는 db가 어디 있느냐로 답한다), 여러 레지스트리를 가로지를 때만 필요해지는 값이라
- **`stale_nodes(pipeline=None, experimenter=None, trainer=None)`**: 그 정의를 채택하면 어느 노드의 아티팩트가 날아가는지를 **채택 전에** 본다 → `{'experimenters': {name: [노드...]}, 'trainers': {name: [노드...]}}`. `Experimenter.stale_nodes`/`Trainer.stale_nodes` 위임
  - **키가 나뉜 이유**: `exp/{name}`과 `trainers/{name}`은 별개 네임스페이스라 한 이름이 양쪽에 있을 수 있고, 평평한 dict면 둘 중 하나가 말없이 사라진다. 이름을 주면 준 것만 답하고 반대쪽은 빈 dict
  - **양쪽 다 노드만 답한다 — Trainer에겐 과소평가다**: 채택은 Predictor도 제거한다. 전체 가격은 `publish_pipeline(dry_run=True, trainers=True)`
  - `pipeline=None`이면 **working copy**를 `self.pipeline.draft()`로 스냅샷 떠서 쓴다 — draft는 등록을 안 하므로 조회가 버전을 찍지 않는다. 찍으면 `set_experimenter`/`set_trainer`의 기본값이 최신이라 **미리보기가 다음 채택 대상을 바꿔버린다**
  - `load_pipeline()`을 넘기면 반대 방향 질문이 된다 — 각 Experimenter가 최신보다 얼마나 뒤처졌나
  - 노드 전용. Trial은 채택이 안 건드리므로 여기 안 나온다
- **`uncollected_trials(experimenter=None, collectors=None)`**: 돌긴 했는데 매칭되는 Collector가 아무것도 못 남긴 Trial. `Experimenter.uncollected_trials`에 위임하고 **`{experimenter: {collector: [trial...]}}`로 중첩**해 돌려준다(같은 Trial 이름이 여러 Experimenter에 있어도 읽히게)
  - 여기 있는 이유는 Collector가 답할 수 없어서다 — 노드 이름으로만 키잉돼 있고 프로젝트를 모른다. 반대로 `Experimenter`는 `trial_store`를 주입받고 레지스트리를 소유해서 세 조각이 거기서 만난다
- **`remove_trial(name)`**: Trial 하나를 프로젝트에서 완전히 지운다 — 정의(`TrialStore.trials`) + 이력(`experiment_hist`, **모든 experimenter**) + 각 Experimenter가 수집한 데이터와 그 `CollectHist`. Trial은 아티팩트를 안 남기는 대신 흔적이 서로 모르는 store들에 흩어져 있고, **그걸 다 보는 건 Project뿐**이라 여기 있다(단일 store 위의 편의 래퍼가 아니라, 주인 없는 교차 연산에 주인을 준 것)
  - 프로젝트 전역 절반(정의 + 전 experimenter 이력)은 각각 SQL 한 문장이고, Experimenter별 절반은 **`experimenters` 순회** → `Experimenter.remove_trial_result(name)` 위임
  - **대상을 고르는 인자가 없다** — 하나 빼면 프로젝트가 더 이상 정의하지 않는 Trial의 결과가 남고, 그 뒤엔 어느 Experimenter가 아직 들고 있는지 아무도 못 답한다
  - **레지스트리로 여는 게 요점이다** — 경로로 `Collectors`만 여는 우회는 내가 든 인스턴스가 아니라서, Collector가 메모리에 든 것(미완성 outer의 inner 버퍼, path 없는 `SHAPCollector`의 `_cache`)을 못 지운다. Experimenter를 여는 비용은 `DataFlow.__init__`이 아무것도 안 읽게 된 뒤로(#139) `__exp.db` + `pipeline.pkl` + 데이터셋 읽기뿐
  - 특정 Experimenter만 다시 돌리고 싶은 거라면 이게 아니라 `e.remove_trial_result(name)`

### Issues (`_issues.py`) / 참조 (`_refs.py`)
가설 → Trial → 결론을 잇는 기록. **`issue.md`가 원본이고 db는 없다** — 판단은 다시 계산할 수 없으므로 db 스키마와 무관한 파일로 두고, 손으로 고쳐도 된다. `prj/`는 전부 `.gitignore` 대상이다.

- `project.issues`: `add(title, body, files)` → 번호 / `note` / `close(id, status, conclusion)` / `reopen(id, reason)` / `edit(id, old, new)`(정확히 한 번 나오는 부분만 치환, 이미 본문에 있던 참조는 모르는 종류(`@bob:x`)라도 다시 검사하지 않는다 — `replace_refs(known=)`) / `get` → `Issue` / `list(status=, ref=)` → dict 리스트 / `file(id, name)` → 경로 / `check()` → 깨진 참조·파일·상태
- 상태는 `open`/`supported`/`rejected`/`inconclusive`. 노트·결론은 본문 끝에 시각 제목을 달아 이어 붙이고, 앞의 내용은 `edit`로만 바뀐다. 머리말 값은 JSON이고 모르는 키는 보존한다
- **본문의 `@kind:name`이 곧 연결이다** — 별도 링크 테이블이 없고 `list(ref=)`가 파일을 훑는다. 종류: `trial`/`issue`/`data`/`pipeline`/`node`/`exp`/`trainer`/`collector`/`predictor`/`file`/`probe`/`finding`/`section`/`artifact`/`code`. 코드 블록·인라인 코드 안은 무시. ASCII 이름이 아니면 `@trial:{이름}`
- **쓸 때 검사하고 버전을 박는다**(`ProjectRefs.pin`): `@data:train` → `@data:train/v1`, `@node:std` → `@node:std/v3`(최신 published). 안 박으면 옛 결론이 새 데이터·새 정의에 대한 말이 된다. 나중에 지워진 대상은 본문에 남고 `check()`가 보고한다
- `Project.resolve('@trial:b16')`: 참조 → 객체. 모든 store를 보는 건 Project뿐이라 여기 있다
- **종류 하나의 뜻은 `_refs.py`의 클래스 하나다**(`KINDS`) — 있는지 확인하고 버전을 박는 `pin`, 객체를 꺼내는 `get`, 이 대상을 포함하는 더 넓은 대상들을 주는 `wider`(버전 없는 이름, probe 결과의 실행 번호. `list(ref=)`가 쓴다). 종류를 추가하면 mllabd의 `SHOWN`(`app.py`), `refs.js`의 `refHref`, `notebooks.py`의 `REF`도 고쳐야 하고, 빠뜨리면 테스트가 실패한다
- **`{{probe:이름/키}}`, `{{probe:이름/번호/키}}`는 쓸 때 값으로 바뀐다**(`probe_value`): 번호가 없으면 성공한 것 중 최신 실행이다(`@probe:이름`은 성공 여부와 무관하게 최신). 제목과 결론에선 바뀌지 않는다. 표는 한 줄을 혼자 차지해야 하고 50행까지, 숫자·문자열은 문장 안에. 출처 `@probe:이름/번호`가 같이 적힌다. 볼 때가 아니라 쓸 때 바꾸므로 `issue.md`만으로 읽힌다
- **`@probe:이름/번호/키`는 결과 하나를 가리킨다**(`split_probe`, 번호가 없으면 성공한 최신 실행). 왼쪽 끝에서 시작해 한 줄에 혼자 있으면 mllabd가 그 자리에 차트·그림·표·값을 펼친다 — 글로 바꿀 수 없는 그래프를 위한 것이라 본문에는 참조만 남는다. 이슈와 finding은 서버가 글을 그 줄에서 나눠 보내고(`split_results` → `parts`), 콘텐츠는 `ref` 블록이다
- 첨부(`files={이름: 값}`): 경로·Figure(`savefig`)·DataFrame(CSV). 본문엔 이름만 쓰면 `files/이름` 링크가 되고, 안 쓴 파일은 끝에 붙는다. 이슈 안에서 이름 재사용은 거부
- 쓰기는 `issues/__lock`을 잡는다 — 노트 하나도 파일 전체를 다시 쓰므로, 안 그러면 동시에 쓴 쪽이 사라진다. 금방 끝나는 일이라 `LOCK_WAIT`(10초)까지 기다린다

### Findings (`_findings.py`)
알아낸 것 하나가 `findings/{id}.md` 하나 — 결론 한 줄(`conclusion`), `status`, `tags` + 본문(근거, 열린 질문). 이슈는 시간순으로 쌓이고, finding은 **지금 맞다고 보는 것**으로 고쳐 쓴다(이전 내용은 안 남는다).

- `project.findings`: `add(conclusion, text, tags, status)` → 번호 / `update(id, ...)`(준 것만 바꾼다) / `edit(id, old, new)` / `get` → `Finding` / `list(status=, tag=, ref=)`(본문 없이 결론만) / `search(words)`(단어가 다 있는 것과 해당 줄) / `check()`. 삭제 메소드는 없다
- 상태는 `tentative`/`confirmed`/`overturned`. 뒤의 둘은 결론이나 본문에 참조가 하나는 있어야 하고, 뒤집을 땐 본문을 새로 줘야 한다
- 저장 형식, 참조 고정, `{{probe:}}`는 이슈와 같은 함수를 쓴다. 첨부는 없다
- 이슈와 finding은 닫지 않은 코드 블록을 거부한다(`closed_code`) — 이슈는 뒤에 노트가 이어 붙어서, 열린 블록이 그 참조까지 코드로 삼킨다. 코드 블록이 시작하는 규칙은 `_refs.FENCE` 하나를 콘텐츠와 같이 쓴다
- **글로 남기는 기록이 함께 쓰는 함수**: `_text_records.py`(머리말, `{{probe:}}` 값, 한 번만 나오는 글 바꾸기, 깨진 참조)와 `_files.py`(번호 목록 `numbered`, 임시 파일을 거쳐 쓰는 `write_text`/`write_json`, 파일 이름 규칙). `_files.py`는 아무것도 import하지 않아서 `CodeStore`도 쓴다

### Content (`_content.py`)
프로젝트당 하나인, 순서 있는 문서. 정의·코드·결과는 프로젝트에 두고 콘텐츠는 참조로 가리킨다 — 한 줄에 혼자 있는 참조는 "여기에 이걸 펼친다", 문장 안의 참조는 언급이다. 목적에 맞는 코드와 표로 완성하는 건 Artifact를 만드는 에이전트의 몫이라 기록을 코드로 바꾸는 규칙을 라이브러리에 두지 않는다. 기록으로 가리킬 수 없는 코드는 직접 쓸 수 있다. 전체를 읽지 않고 필요한 곳만 읽고 고치는 것이 목적이라 모든 메소드가 절이나 블록 단위다.

- `project.content`: `toc(name=, depth=)`/`read(name, block=)` → `Section`·`Block`/`search(words)`(단어가 다 든 블록과 해당 줄)/`check()`, `set_title`/`add`/`update`/`move`/`remove`(목차), `write`/`edit`/`replace`/`insert`/`drop`(내용 — **바뀐 블록 번호를 돌려준다**)
- 저장은 프로젝트 폴더 **옆**의 `{폴더 이름}_content/`: `content.json`(제목 + 목차 트리)과 절마다 `{name}.md`. git에 남기려고 `prj/` 밖에 두고, 이름에 폴더 이름을 넣어 나란한 두 프로젝트가 같은 콘텐츠를 가리키지 않게 한다. lock은 `{prj}/__lock`이라 콘텐츠 폴더에는 안 생긴다
- `load(text)`: 글 하나로 여러 절을 끝에 추가한다(`parse_sections`) — `# [이름] 제목`에서 `#`의 수가 깊이, 바로 아래 `> 요약`. 전부 검사한 뒤에 쓰고, 이미 있는 이름은 거부한다
- 절은 변하지 않는 이름으로, 블록은 절 안의 번호로 가리킨다. 목차 번호는 위치에서 계산한다
- 블록은 세 종류다(`parse_blocks`): 왼쪽 끝에서 시작하는 ` ```python `이 `code`, 왼쪽 끝에서 시작해 한 줄에 혼자 있는 참조가 `ref`, 그 사이가 `text`. 읽은 형태 그대로 쓴다 — 코드 블록을 코드 없는 글로 `replace`하면 거부한다
- 쓸 때 이슈처럼 참조를 검사하고 버전을 박으며, 코드는 문법만 검사한다. `{{probe:}}`는 바꾸지 않는다

### Artifacts (`_artifacts.py`)
프로젝트가 밖에 내놓는 완성품 — 콘텐츠로 만든 노트북 묶음, 임베딩 표, 모델 파일. 올리는 일이 publish다. 이 문서의 다른 곳과 코드(`ArtifactStore`)에서 "아티팩트"는 노드의 `obj.pkl`/`result.pkl`이고 이것과 무관하다.

- `project.artifacts`: `publish(items, title=, to=, note=, sources=)` → `Artifact` / `get(id, version=None)` / `versions(id)` / `list()`(최신 버전만). `to=`는 그 id의 다음 버전이고 이전 버전은 그대로 남는다. 제목만 버전이 아니라 Artifact에 속한다(`artifact.json`). 삭제 메소드는 없다
- `artifacts/{id}/v{n}/`: `record.json` + `files/`. 임시 폴더에 다 쓴 뒤 lock을 잡고 이름을 바꾸므로 일부만 올라가는 일이 없다
- 형식은 `_writer`가 정한다: DataFrame은 Parquet, 배열은 `.npy`, 그림은 PNG, 단순 값은 JSON(NaN과 무한대는 `null`), 경로(문자열도)는 복사. **pickle은 쓰지 않는다** — mllabs 없이도 열려야 해서. 그 밖의 값은 거부
- `sources`는 참조고 다른 글처럼 버전을 박는다. `@section:`은 버전이 없어서 그 절과 아래 절들의 내용을 `record.json`에 같이 남기고, `outdated`가 지금 내용과 비교한다
- 라이브러리는 콘텐츠를 파일로 바꾸는 규칙을 갖지 않는다 — 만드는 건 에이전트의 몫이다

`Project.describe(title=, description=)`는 `project.md`에 프로젝트 소개를 쓴다(준 것만 바꾼다). `title`/`description` property로 읽는다. `status()`에는 제목만 나온다.

### Probes (`_probes.py`)
Trial이 아닌 빠른 실험의 코드·인자·결과를 프로젝트에 남긴다. 함수는 `def f(prj, **인자)`이고 `{이름: 값}`을 돌려준다.

- `project.probes`: `run(name, func=None, **params)` → `Probe`(실패하면 기록하고 다시 던진다) / `run_many(name, func=None, params=[...])` → 리스트(차례로 실행, 실패해도 계속) / `get(name, number=None)` / `list(name=None)` / `names()`. `func`를 생략하면 최신 기록의 코드를 쓴다. 소스 문자열도 받는다(함수 하나만)
- `probes/{name}/{n}/`: `code.py` + `record.json`(상태·인자·시각·에러·단순 값) + `files/`(pickle/PNG/복사한 파일). 실행마다 새 번호, 덮어쓰지 않는다. 삭제 메소드는 없다
- **저장한 코드가 곧 실행한 코드다** — 넘겨받은 함수가 아니라 소스를 빈 네임스페이스에서 `exec`한 것을 부른다. 그래서 바깥 이름은 안 보이고, 돌리기 전에 `symtable`로 찾아 한 번에 거부한다. 직접 만든 `.py`의 import도 거부(코드가 안 남으므로) — 설치 위치(site-packages, editable 설치의 소스 폴더)로 구분
- 같은 프로세스에서 돌므로 이미 import된 모듈은 다시 로딩되지 않고, 그 모듈의 전역 설정도 공유된다
- 저장할 수 없는 값 하나 때문에 나머지를 잃지 않는다 — 경고하고 그 값만 `not stored`
- **`view(값, 'line', x=, y=, hue=)`**(`_view.py`): 결과를 어떤 차트로 볼지 달아 둔다(선택). `record.json`의 그 값 옆에 `view`로 남고 `probe.views`로 읽는다 — `probe[key]`는 그대로 원래 값이다. 없는 열이면 경고하고 view만 뺀다
  - 그리는 코드는 여기 없다 — 차트 이름은 mllabd 화면의 것이라 이름이 맞는지는 검사하지 않는다. 열 이름은 `as_table`이 정한다(인덱스는 `index`, 전부 문자열, MultiIndex는 ` / `로 이음) — 검사와 화면에 보내는 데이터(`table_data`, 5,000행까지 샘플)가 같이 쓴다
- 참조는 `@probe:name` → `@probe:name/3`(쓸 때의 최신 번호), 결과 하나는 `@probe:name/3/key`

### 기록 조회 (`_records.py`)
데이터 없이 디렉토리의 기록만으로 답하는 조회. `ExperimenterRecords(path, trial_store, datastore)`/`TrainerRecords(path)`는 데이터셋을 드는 자리가 없다(`datastore`는 Collector 레지스트리를 조립할 때만 넘긴다).

- **판정은 `ExperimenterQueries`/`TrainerQueries` 한 곳에 있고 `Experimenter`/`Trainer`도 이걸 상속한다** — `_pending_folds`/`_refusal`/`_collect_gaps`/`stale_nodes`/`collect_errors`/`uncollected_trials`/`error_nodes`, Trainer는 `_nodes_for`/`_reach_of`/`stale_nodes`. 그래서 `pending_trials`와 `exp()`가 갈라질 수 없다. 상속하는 쪽이 내놓을 것은 `_fold_counts`(outer별 inner 수)와 store들뿐
- `_trial_states()` → `{이름: 'done'|'error'|'partial'|'not_started'|'mismatched'}` — `status`/`pending_trials`/`mismatched_trials`와 mllabd 화면이 이걸 쓴다. 이력을 한 번에 읽는다. 노드는 `node_states(store, names, folds)` → `{이름: ('built'|'error'|'partial'|'not_built', 빌드된 fold 수)}`
- fold 수는 저장된 `split_indices`로 센다. 없으면 splitter의 `get_n_splits()`, 데이터가 있어야 셀 수 있는 splitter면 `ValueError`(추측하지 않는다)
- `collectors`는 처음 쓸 때 조립한다 — 프로젝트 밖 모듈의 metric 함수를 import하므로, 안 쓰는 조회까지 그 모듈을 요구하지 않게. 수집 이력(`_collect_hist`), 정의(`collector_store`), 저장 위치(`collector_locations()`)는 조립 없이 읽는다

### 작업 lock (`_lock.py`)
Experimenter/Trainer 디렉토리를 바꾸는 작업은 한 번에 하나다. 조회는 lock을 안 잡고, 여는 것(`load_*`)은 디스크에 아무것도 안 쓴다.

- **`OperationLock(path)`**: `{path}/__lock`에 거는 OS 파일 lock(`fcntl.flock`, Windows는 `msvcrt.locking`). 프로세스가 죽으면 풀린다. 이미 잡혀 있으면 기다리지 않고(`hold(wait=초)`를 주면 그만큼 기다린 뒤) `LockedError` — 파일에 적힌 pid·작업·시작 시각을 알려준다. 같은 객체의 같은 스레드에서만 재진입된다
  - msvcrt lock은 다른 프로세스의 읽기까지 막으므로, 적힌 내용과 떨어진 먼 바이트에 건다
  - 잡은 뒤 파일이 지워진 것이면(같은 파일인지 `samestat`) 다시 잡는다
- **`@operation`**: `set_pipeline`/`_move_data`/`reset_nodes`/`build`/`exp`/`recollect`/`remove_trial_result`, `train`/`remove_predictor`/`save`, `Collectors`의 `set_collector`/`remove_collector`/`remove_results`(Experimenter의 `_operation`을 넘겨받는다. 단독 레지스트리는 lock이 없다). `Project.promote`는 Trainer의 `_operation`을 직접 연다
- **`change_id`**(meta 컬럼): 작업이 시작할 때 NULL로 비우고 끝날 때 새 id를 적는다. lock을 잡은 뒤 자기가 아는 값과 다르거나 NULL이면 `_reopen()` — 객체는 그대로 두고 내용을 전부 다시 읽는다. NULL이 "끝나지 않은 작업"이라서, 작업 도중에 연 객체와 죽은 작업 뒤에 남은 객체도 다시 읽는다
- 여럿에 걸친 작업(`publish_pipeline`/`update_data`/`remove_trial`)은 대상의 lock을 전부 잡은 뒤에 시작한다(`Project._operate_on`). 이미 있는 Trial의 재정의도 모든 Experimenter의 lock이 필요하고, 새 Trial은 필요 없다
- `removing(path, owner)`: lock을 잡고 디렉토리 내용을 지운다. 색인·이력 삭제도 그 안에서 한다
- `Project.build`/`exp`/`recollect`/`train`은 lock을 잡은 뒤에 OS 로그를 연다 — 반대로 하면 거부될 호출이 실행 중인 쪽의 `master.log`를 비운다

### ArtifactStore (`_store.py`, 공통 인터페이스)
`NodeStore`/`TrialStore`가 공유하는 메소드 모양의 base class. 두 그룹:
- **아티팩트** (`write_objs`/`get_objs`/`get_obj`/`get_result`/`list_nodes`/`status`/`reset_node`) — **`NodeStore`만 전부 구현**. `TrialStore`는 상속만 하고 하나도 오버라이드하지 않음 — Trial은 아무 데도 아티팩트를 안 남기므로 서빙할 obj/result 자체가 없음. 상속해두는 이유는 base가 `NotImplementedError`를 던져서, `TrialStore`에서 호출하면 `AttributeError` 대신 의도가 분명한 에러가 나기 때문
- **`stores_artifacts`**(클래스 속성, base `False` / `NodeStore` `True`): 위 두 그룹 중 어느 쪽을 실제로 구현하는지를 코드가 읽을 수 있는 형태로 만든 것. 덕분에 호출부는 executor에 "그 job 종류의 기록을 소유한 store"를 그냥 넘기고, 저장할 게 있는지는 executor가 store에 물어본다
- **히스토리** (`record`/`get_hist`/`get_status`/`get_info`/`remove_hist`) — 둘 다 각자 자기 테이블에 대해 구현. `TrialStore`가 (이미 한 Experimenter에 스코프된 `NodeStore`엔 없는) experimenter 이름을 키로 하나 더 쓰기 때문에 override 시그니처가 서로 달라, base에선 `*args, **kwargs`로만 선언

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

### Experimenter (`_experimenter.py`)
- **Project 의존성 없음. 주입받는 건 `datastore`와 `cache`** — 생성자: `Experimenter(path, name, datastore, data, data_version=None, sp=, sp_v=, splitter_params=, title=, cache=, trial_store=)`. `datastore`는 자기 `collectors`에도 그대로 넘긴다. store는 `ExperimenterStore(self.path)`로 **자기가 만들고**, Pipeline은 `set_pipeline()`으로만 채택
  - **`data`는 데이터셋 이름**이고 필수다. `data_version=None`이면 `datastore.resolve_version`이 최신으로 확정 → `data_name`/`data_version`/`data`(`wrap(datastore.get(...))`)로 들고 있고 meta에 저장. splitter에는 `unwrap(self.data)`
  - **생성자 = 신규 생성**. split을 다시 계산하고 상태를 새로 씀 → 기존 디렉토리에 대고 부르면 재개가 아니라 처음부터 다시 시작
  - 복원은 **`Experimenter.load_experimenter(path, datastore, cache=None, trial_store=None)`** staticmethod. 데이터셋 이름과 버전은 meta에서 읽으니 넘길 게 `datastore`뿐이다. `{path}/__exp.db`가 없으면 `KeyError` — store를 만들기 **전에** 검사한다(안 그러면 없는 Experimenter의 디렉토리와 빈 db를 만들어놓고 실패함)
  - `Project.set_experimenter(...)`가 하는 일은 경로 + `cache` + ProjectStore 이름 등록 + (버전을 줬으면) `set_pipeline` 뿐
- **이름이 식별자**: 경로는 `{project}/exp/{name}`, `TrialStore` 이력의 키도 이 이름. UUID 없음
- **Pipeline은 객체로 지정** — `set_pipeline(pipeline)`이 이미 로드된 `Pipeline`을 받아 채택하며 **`require_published_pipeline`으로 draft를 거부**(Trainer와 같은 게이트, 버전 제한은 없음). 예전엔 아무 status나 받았는데 — 편집 중인 정의로 실험하는 게 실험의 목적이라는 근거였다 — Trial이 버전을 들고 오면서 무너졌다: 채택한 draft는 대조할 번호가 없다. 이 클래스는 버전으로 파이프라인을 **로드할 방법 자체가 없다**(project 참조가 없음) — 번호로 지정하려면 `Project.set_experimenter(..., pipeline_version=)`. `pipeline_version`은 **property**로 `self.pipeline`에서 읽는다(복사본을 두지 않으므로 어긋날 값이 없음)
  - 채택한 Pipeline은 **실험 디렉토리의 `pipeline.pkl`로 저장되고 `load_experimenter()`가 그걸 다시 읽는다** — Project 없이도 마지막에 채택한 Pipeline이 복원됨. **생성자는 안 읽는다** — `Pipeline.empty()`로 두고 `_save()`가 meta를 기본값으로 덮어쓰므로, 기존 디렉토리에 대고 생성자를 부르면 provenance가 사라진다. `Project.set_experimenter`가 이미 있는 이름을 거부하는 이유(#128)
  - **미채택 상태는 `None`이 아니라 `Pipeline.empty()`다** — 파이프라인이 없는 건 결손이 아니라 정상 상태다(Trial은 DataSource를 직접 읽으므로 노드가 하나도 없어도 `exp()`가 돈다). 객체로 말하면 소비자가 전부 분기 없이 맞는다: `build()`는 job이 없고, `topo_order()`는 빈 리스트, `check_data_compatibility`는 공허 통과 — `_require_pipeline()` 같은 게이트가 필요 없다. 프로젝트 안에서는 이게 곧 v0
  - 버전 전환 시 `pipeline.diff_from(self.pipeline)`으로 stale 판정 → `reset_nodes()`로 해당 노드 아티팩트만 제거. Trial은 건드리지 않음("Staleness" 섹션)
    - **단, 지금 것이 비어 있으면 diff를 아예 안 한다**(`if not self.pipeline.is_empty`). 빈 Pipeline은 "아직 아무것도 채택 안 함"이지 "빌드된 게 없음"이 아니다. 반대 방향(실제 → v0)은 정상 판정이라 전부 stale이 맞다
- `cache`(`DataCache`, optional) — `None`이면 캐시 없이 동작. store는 optional이 아니라(자기가 만듦) standalone Experimenter도 meta/splitter/Pipeline이 전부 저장됨
- **`collectors`**: `Collectors({path}/collectors)` — 생성자에서 만들고(생성자가 곧 복원) `node_store`와 같은 자리. Collector가 쓰는 건 전부 노드 이름만으로 키잉되므로 **경로가 두 Experimenter를 가르는 유일한 수단**이다 — 프로젝트 전역 레지스트리였다면 이름이 겹치는 Trial마다 서로의 결과를 덮어썼다(무증상, 그리고 하필 비교가 필요한 바로 그 경우에). 대가는 Experimenter 간 비교가 store N개에 대한 읽기가 되는 것(#130)
- **`trial_store`**(`TrialStore`, optional): 실행할 Trial을 읽고 결과를 기록하는 곳. `cache`처럼 **생성자에서 한 번** 주입 — 프로젝트에 하나뿐이고 Experimenter 수명 동안 바뀌지 않는다. **영속화 안 함**: 프로젝트 레벨 객체라 자기 디렉토리만 아는 Experimenter가 찾아낼 방법이 없고, 상위 레이아웃을 추측하는 건 이 구조가 피해온 암묵 결합. 없으면 `_require_trial_store()`가 두 공급 경로를 안내하며 `RuntimeError`
- **`data_stale(version=None)`**: 데이터 버전을 옮기면 무엇이 영향받나 — "데이터 버전 이동" 섹션. **`stale_trials(pipeline)`**: 채택하면 재현 불가가 될 Trial
- **`stale_nodes(pipeline)`**: `set_pipeline(pipeline)`이 지울 노드 이름(정렬). **`set_pipeline`이 이걸 호출한다** — 미리보기와 실제가 한 구현이라 갈라질 수 없다
  - **사후에 물을 수 없어서 사전에 묻는다**: staleness는 두 Pipeline 비교로 파생되자마자 삭제로 소비되고 어디에도 안 남는다. 채택이 끝난 디스크엔 stale한 아티팩트가 없다(지워졌으니까)
  - 아직 아무것도 채택 안 했으면 `[]` — 빈 Pipeline은 "이전 정의 없음"이지 "빌드된 게 없음"이 아니라, 그것과 비교하면 전 노드가 나온다
  - 이름일 뿐 아티팩트가 있다는 주장은 아니다 — 실제로 잃는 게 뭔지는 `get_status(name)`
  - builder는 `TypeError`. 여기서 빌드하지 않으므로 묻는 행위가 publish하지 않는다
- **`collect_errors(collectors=None)`**: 이 Experimenter의 레지스트리에 기록된 수집 실패 행(`status='error'`). `None`이면 **이력 전체** — 등록에서 이미 빠진 Collector가 남긴 것도 포함한다(실패는 실제로 일어났으므로). 이름을 주면 그것만. `Project.collect_errors`가 이걸로 읽는다
- **`uncollected_trials(collectors=None)`**: 여기서 *돌아간* Trial 중 매칭되는 Collector가 아무것도 못 남긴 것 → `{collector: [trial...]}`. **어느 단일 store도 답할 수 없는 유일한 질문**이라 여기 있다 — `experiment_hist`(무엇이 돌았나, 프로젝트 소유지만 이 이름으로 키잉), `collect_hist`(무엇이 수집됐나, 레지스트리 소유), `Connector.match`(어느 Collector가 붙나)가 `trial_store` 주입 덕에 이 객체 안에서 만난다
  - **`'built'`인 fold만 본다**: 안 돌아간 Trial은 수집 문제가 아니라 `Project.pending_trials`의 몫이고, 그걸 섞으면 `remove_trial_result`가 멀쩡한 이력을 지운다
  - **행의 부재 / `'error'` / `'empty'`가 전부 같은 쪽**이다 — 셋 다 남은 게 없다는 뜻. 손으로 쓰면 부재만 잡혀서 실패가 조용히 빠진다(#130이 지목한 cell 51의 실제 버그)
  - fold 하나라도 빠지면 보고한다 — `StackingCollector`처럼 outer 전체가 한 번에 차야 저장되는 Collector가 있어서 부분 수집도 실패다
- **`recollect(collectors=None, trials=None, n_jobs=1, gpu_id_list=None, logger=None)`**: 끝난 fold에서 빠진 수집만 채운다(`Project.recollect(experimenter, ..., os_log=True)`가 대행). 모델이 없으니 재학습은 하지만 **`experiment_hist`는 안 건드린다**
  - 대상은 `_collect_gaps`가 `collect_hist`로 고른다 — 행이 없거나 `'error'`인 inner가 있는 outer를 통째로. `'empty'`는 같은 설정이면 또 비므로 제외(그래서 `uncollected_trials`보다 좁다, `exist='replace'`가 이력을 지우면 다시 대상). 안 끝난 outer(`_pending_folds`)는 `exp()`의 몫
  - **빠진 Collector 조합별로 묶어 따로 실행한다** — job에 이미 수집한 Collector를 붙이면 다시 학습한 모델의 결과로 덮어쓴다
  - 시작 전에 대상 outer의 버퍼(`abort_node`)와 `collect_hist` 행을 비운다 — 도중에 끊겨도 옛 `'collected'` 행 때문에 다 찬 것처럼 보이지 않게
  - 재학습 실패는 `RecollectTracker`가 붙였던 Collector들의 `'error'` 행(`phase='run'`)으로 남긴다 → 다음 호출이 다시 시도
  - **재현 가능한 Trial만 대상이다** — 다시 학습한 결과를 기존 결과 옆에 붙이는 일이라서. 재현 불가면 이름을 지정했을 때 `ValueError`, 아니면 로그만 남기고 건너뜀. 파이프라인 버전 번호가 달라도 재현 가능하면 채운다
- **`remove_trial_result(name)`**: 이 Experimenter가 가진 Trial *결과*를 지운다 — `self.collectors.remove_results(name)`(수집 데이터 + `CollectHist` 행) + 이 Experimenter의 `experiment_hist` 행 → **다음 `exp()`가 그 Trial을 다시 돌린다**(fold 스킵의 유일한 근거가 이력이므로). 다른 Experimenter의 기록도, 정의(프로젝트 소유)도 안 건드림. `trial_store`가 없으면 이력 절반은 건너뜀. 정의도 결과도 없는 이름은 `KeyError`(정의만 사라진 Trial의 결과는 지울 수 있다)
- **pipeline을 쓰는 것들** (미채택이면 빈 Pipeline이라 에러가 아니라 무동작):
  - `build(nodes=None, rebuild=False, n_jobs=1, gpu_id_list=None, logger=None)` — 노드 빌드
  - **`exp(trials, collectors=None, n_jobs=1, gpu_id_list=None, logger=None)`**
    - `trials`: **Trial 이름 리스트**. 이름 하나가 이 Experimenter의 fold 전 조합을 뜻하며, fold 지정은 호출부의 몫이 아니다
    - **이름이지 인스턴스가 아니다** — 정의는 주입된 `self.trial_store`에서 꺼낸다. Trial은 프로젝트 소유인데 예전엔 등록이 `exp()`의 부수효과라, 실행하지 않고는 프로젝트에 넣을 수 없었고 한 Experimenter가 다른 Experimenter가 쓰던 이름을 조용히 재정의할 수 있었다. 저작은 `Project.set_trial`, 여기는 실행만
    - 미등록 이름은 `KeyError`, 이름 자리에 `Trial`을 넘기면 `TypeError`(안 잡으면 sqlite 바인딩 에러로 새어나가 원인이 안 보임)
    - `collectors`: **이 Experimenter의 `self.collectors`에 등록된 이름 리스트**. `None`=전부, `[]`=수집 안 함. 인스턴스를 넘기면 `TypeError`(`_resolve_collectors`) — 레지스트리가 모르는 Collector는 여기 쓸 자리가 없어서 조용히 이 Experimenter 밖에 결과를 떨군다. 미등록 이름은 `Collectors.resolve`가 `KeyError`
    - 끝날 때 `'error'`/`'empty'` 수집 결과가 있으면 Collector와 Trial 이름을 `logger.warning`으로 알린다(`recollect`도 — `TrialHistTracker.uncollected`를 모아 `_warn_uncollected`). 재학습 실패(`phase='run'`)는 job 에러로 이미 보고되므로 빠진다
    - 수집 이력은 항상 `self.collectors.hist` — 한 호출의 선택이 아니라 Experimenter에 속하므로 인자가 없다
    - **버전이 다르면 job을 안 만들고 `ValueError`** — `trial.pipeline_version != self.pipeline_version`. 결과가 돌지도 않은 정의 밑에 쌓이고, 수집 데이터는 노드 이름+fold로만 키잉돼 버전이 안 들어가서 한 이름의 두 버전이 서로의 메트릭을 덮어쓴다
      - **단, job이 생길 자리에서만 따진다** — fold 상태를 먼저 보고 남은 게 없으면 버전 대조 없이 넘어간다. 쓸 결과가 없으면 잘못 쌓일 것도 없고, "같은 이름을 다시 넘기면 이어진다"가 완료된 라운드에 대해서도 참이어야 한다(안 그러면 노트북을 위에서부터 다시 돌리는 게 에러가 된다). 일부 fold만 남았으면 그대로 거부 — 거기가 정확히 새 결과가 옛 결과 옆에 붙는 자리다
    - **`_make_jobs(trials)`가 fold 조합을 만든다** — 이름마다 `(outer_idx, inner_idx)` 전 조합을 돌며 `Job(name, spec, outer_idx, inner_idx, flow, need_gpu)` 생성. skip 판정은 `trial_store.get_status(name, self.name)`의 fold별 status로만 하므로, **같은 이름을 다시 넘기면 중단된 실행이 이어진다**(반복이 아니라). 정의 조회·spec·GPU 판정은 fold당이 아니라 이름당 1회
      - **재실행 단위는 outer fold다** — outer 하나에 `'built'`가 아닌 inner가 하나라도 있으면 그 outer의 inner를 전부 다시 돈다. inner를 모아 집계하는 Collector(Stacking/ModelAttr/Process)는 outer가 찰 때까지 inner를 메모리에 들고 있어서, 끝난 inner가 `'built'`로 스킵되면 그 outer는 영영 안 찬다(실패 후 재실행, 다른 세션에서 이어 돌리기 둘 다). 판정은 이력만 보고 하고 실패 시점엔 아무것도 안 지운다 — 멀티워커에서 늦게 끝난 형제 fold가 `'built'`를 다시 쓰는 경합이 없다. 다시 수집돼도 덮어쓰기라 중복이 없다. 대가는 실패한 outer의 나머지 inner 재실행뿐
      - **다시 돌 outer는 시작 전에 비운다**(`_reopen_outers`) — 그 outer의 `'built'` 행과 Collector 버퍼. 안 비우면 재실행이 도중에 끊겼을 때 옛 `'built'` 행과 새 행이 합쳐져 다 끝난 outer로 보이고, 버퍼에 남은 옛 inner가 새 inner와 섞여 저장된다. `'error'` 행은 남긴다 — 어차피 미완성으로 판정되고, 아직 다시 안 돈 실패의 기록이라서
    - `TrialHistTracker`가 fold별 done/error를 이력에 기록(등록은 안 함)
  - `n_jobs`는 실제 작업 수로 상한 처리 (`min(n_jobs, len(jobs))`) — 유휴 워커/progress bar 방지
  - `get_node_info()`: 노드 요약 Markdown
- **pipeline 불필요** (디스크 상태만으로 동작): `get_status(node_name)`, `reset_nodes(nodes)`, `error_nodes(nodes=None)`, `get_objs(node_name, outer_idx=0, inner_idx=0)`
  - **`reset_nodes`는 하위 노드까지 지운다**(Trainer와 같다) — 하위 노드는 조상 출력으로 fit됐고, 다시 빌드한 조상이 같은 출력을 낸다는 보장이 없다(seed 없는 shuffle, cross-fit, NN). 지운 노드 목록(위상 순)을 반환하고 캐시도 그 전부를 비운다. `build(rebuild=True)`는 그 목록까지 같이 다시 빌드한다. 하위 노드를 찾는 데 채택한 Pipeline을 쓰지만, 채택한 Pipeline에 없는 이름은 `KeyError`다
  - **넷 다 Pipeline 노드 전용.** Trial은 디스크에 아무것도 안 남기므로 `get_status`는 몇 번을 돌렸든 `None`, `reset_nodes`는 `KeyError`, `get_objs`는 `FileNotFoundError`. Trial 쪽 대응물은 `trial_store.get_status(name, exp.name)` / `Project.error_trials(experimenter=)` / `remove_trial_result(name)` / (모델 대신) Collector가 모은 결과
  - **에러 보고가 갈리는 기준은 이력의 주인이다** — 노드 이력은 Experimenter의 `node_hist`, Trial 이력은 프로젝트의 `experiment_hist`. 예전엔 한 메소드가 둘을 합쳐 내놨는데 노드인지 Trial인지 구분이 안 됐다
  - **셋 다 문자열이 아니라 dict 리스트를 낸다**(`error_nodes`/`error_trials`/`collect_errors`) — 사람이 볼 땐 호출부가 `pd.DataFrame(...)`으로 감싸고, 코드가 먹을 땐 파싱이 없다. 그래서 `show_` 접두사도 없다. 에러 페이로드를 파내는 건 `_common.error_payload`가 공유(노드·Trial은 `info['error']` 아래, 수집은 최상위 + `phase`라 병합)
- **OS log capture** (`open_os_log`/`close_os_log`/`os_log`/`get_worker_logs`): `OsLogMixin`(`_os_log.py`) — Trainer와 공용. 쓰는 건 `self.path`와 `self._os_log_state`(클래스 속성 기본값 `None`)뿐이다
  - **워커 로그 조건은 둘이 다르다**(`_worker_log_dir`) — Experimenter는 capture가 open일 때만, Trainer는 `n_jobs>1`이면 항상 워커 로그를 파일로 보낸다
  - `open_os_log(log_path=None)`: 이 프로세스의 OS-level stdout/stderr(fd 1/2)를 `{path}/__worker_logs/master.log`(기본값)로 dup2 리다이렉트 — `self._os_log_state`에 원본 fd/`sys.stdout`·`stderr` 백업 보관. 이미 open이면 에러
  - `close_os_log()`: 리다이렉트 원복. open 안 된 상태에서 호출하면 no-op
  - `os_log(log_path=None)`: 위 둘을 감싼 컨텍스트 매니저 — `with e.os_log(): e.build(n_jobs=1); e.exp(n_jobs=4)`
  - open~close 구간 동안 `n_jobs=1`인 `build`/`exp`는 같은 프로세스라 마스터 리다이렉트가 그대로 캡처하고, `n_jobs>1`이면 그 구간에 한해 `log_dir`이 전달돼 워커 stdout/stderr도 `{path}/__worker_logs/worker_{i}.log`로 리다이렉트됨
  - `sys.stdout`/`stderr`는 원본 fd의 dup으로 rebind되므로 `DefaultLogger`의 진행률 등 Python 레벨 출력은 콘솔에 그대로 보인다 — dup2로 fd 1/2만 돌리기 때문에 native(C-level) 직접 write만 잡힘
  - `get_worker_logs(worker=None)`: 캡처된 네이티브 출력 — `{worker_idx: text, 'predictor_{i}': text, 'master': text}`. 매 실행마다 덮어씀
  - Trainer의 Predictor 워커는 `predictor_{i}.log`에 쓴다(`_execute_multi(log_name='predictor')`) — `train()` 하나가 노드와 Predictor로 executor를 두 번 부르므로, 이름이 같으면 뒤가 앞을 지운다
- `get_train_data(edges, o_idx=0, i_idx=0)` / `get_valid_data(...)` / `get_test_data(...)`: 출력 추출 헬퍼
- `get_split(o_idx=0, i_idx=0)` → `{'train', 'valid', 'test'}` 행 번호(사본). inner split이 없으면 `valid`는 `None`
- 저장/로드: meta/splitter는 **그 Experimenter의 `{exp_path}/__exp.db`**(`_directory_store.py`) — `experimenter(name PK, data_name, data_version, title, pipeline_version, splitters BLOB)`. 프로젝트 전역 experimenter db는 없다
  - **`pipeline_version`이 NULL인 경우는 채택 전(`Pipeline.empty()`)뿐이다.** draft는 이제 채택 자체가 안 되고, 프로젝트 안에서는 `set_experimenter`가 곧바로 최신 published(아무것도 빌드 안 했으면 v0)를 채택시켜서 이 상태가 관측되지 않는다 — standalone에서 `set_pipeline` 없이 돌릴 때만 남는다(그때는 Trial 스탬프도 `None`이라 게이트가 공허 통과한다)
  - splitter 객체(`sp, sp_v, splitter_params`)는 ref-직렬화 불가라 컬럼이 아니라 **BLOB**(pickle)
  - **계산된 `split_indices`도 그 BLOB에 같이 있고, 열 때 그대로 쓴다** — seed 없는 splitter는 다시 계산하면 fold가 바뀌어 옛 결과와 섞인다. `_move_data`는 인덱스와 `data_version`을 한 트랜잭션에 쓴다(인덱스가 그 버전의 행을 가리키므로). BLOB에 없으면 다시 계산한다
  - 생성자는 split을 두 번 계산해서 다르면 경고한다 — 저장해도 다시 만들 때는 같은 fold가 안 나오므로. `random_state`를 들여다보지 않는 이유는 직접 만든 splitter와 `RandomState` 객체를 놓쳐서

### DataCache (`_cache.py`)
- `cachetools.LRUCache` 기반, 용량(bytes) 단위 관리. 크기는 `_get_data_size`가 **`DataWrapper`면 `.data`를 벗겨서** 잰다(pandas/cudf `memory_usage(deep=True)`, polars `estimated_size()`, numpy `nbytes`) — 캐시에 들어가는 건 대부분 wrapper라 벗기지 않으면 전부 `sys.getsizeof` ≈ 48바이트로 잡혀 예산이 안 찬다. `Project`가 소유(`project.cache`)해서 모든 Experimenter/Trainer가 공유
- 키는 **`(scope, node, typ)`** — `typ`은 `'train'`/`'valid'`/`'test'` **셋 다**. 노드 출력 중 예산 밖에 있는 건 없다
- `scope`는 그 fold를 만든 `TrainDataFlow`가 **자기 생성자에서 만드는 랜덤 id**(`self.scope = uuid.uuid4().hex`). 경로 문자열을 쓰지 않는 이유: Experimenter/Trainer를 Project 없이 독립 생성하고 `cache=`를 외부 주입받을 수 있으므로, 서로 다른 물리 디렉토리가 우연히 같은 상대경로 문자열이 되어 충돌할 수 있음
  - **`TrainDataFlow` 인스턴스 하나 = 정확히 그 Experimenter/Trainer의 그 fold 하나**(fold마다 새로 만들고 공유 안 함)라, 인스턴스 자신의 랜덤 id만으로 이미 어디의 어느 fold인지가 유일하게 식별됨 — `outer_idx`/`inner_idx`를 키에 또 넣지 않는 이유
  - 트레이드오프: 리로드하면(새 Python 인스턴스 = 새 scope id) 이전 인스턴스가 캐싱해둔 항목은 다시 못 만남 — cache miss일 뿐 잘못된 값이 나오는 게 아니라 허용 가능한 손실로 판단
- `get_data(scope, node, typ)`, `put_data(scope, node, typ, data)`
- `clear_nodes(nodes)`: 특정 노드들의 캐시 삭제(이름만 매칭 — scope 무관하게 지움. 여러 Experimenter/Trainer가 같은 노드 이름을 쓰면 서로의 캐시까지 같이 지워짐. 안전하지만 낭비 — 미해결)

### DataStore (`_data_store.py`)
이름 있는 데이터셋의 버전 레지스트리(#151). main/ext 구분이 없다 — 모든 데이터셋이 이름 하나씩. **Pipeline 버전과 무관한 별개 축**이다(DataSource는 입력의 모양만, 어느 데이터의 몇 번 버전인지는 쓰는 쪽이 말한다).

```sql
versions(name, version, created_at, note, n_rows, rows_since)   PK(name, version)
dataset_descriptions(name PK, text)   column_descriptions(name, col, text)   PK(name, col)
columns(name, version, col, pos, dtype, since)                  PK(name, version, col)
```
- 파일은 `{path}/{name}/v{n}.pkl`, db는 `{path}/data.db`. 이름 규칙은 `_common.check_name`. 번호는 **v1부터**(Pipeline의 v0 같은 "빈 상태"가 데이터엔 없다), `MAX+1`이라 지운 번호는 재사용 안 됨
- **`set(name, data, note=None)`**: 최신 버전을 읽어 `DataWrapper.diff_from`으로 **값 비교**. 아무것도 안 다르면 **최신 번호를 그대로 반환하고 아무것도 안 쓴다**(`PipelineBuilder.build()`와 같은 규칙 — prep을 다시 돌려도 버전이 안 쌓임)
- **`since`(컬럼별)**: 그 컬럼의 지금 값이 몇 번 버전부터인가. 새 버전에서 바뀐/추가된 컬럼은 새 번호, 나머지는 이전 `since`를 물려받는다. **행이 바뀌면 전 컬럼이 새 번호**. `rows_since`는 행 정체성의 같은 값
  - 그래서 두 버전 사이의 변화(`diff(name, old, new)`, `diff_from`과 같은 모양)를 **데이터를 안 읽고** `since` 비교만으로 답한다 — 건너뛴 버전(v2→v5)도 diff를 이어붙일 필요 없이 정확. 별도 diff 컬럼을 두지 않는 이유(한 사실은 한 곳)
  - 받아들인 부정확: 값을 바꿨다가 옛 값으로 되돌린 컬럼은 새 `since`를 받아 바뀐 것으로 읽힌다 — 남는 쪽이 아니라 더 지우는 쪽이라 안전
  - `col`은 `str(col)`로 저장(numpy의 정수 컬럼은 `'0'`, `'1'`), `pos`가 원래 순서
- **`describe(name, text=None, columns={컬럼: 설명})`**: 데이터셋과 컬럼의 뜻. 읽는 건 `description(name)`/`column_descriptions(name, version=None)`(그 버전에 있는 컬럼만). 버전이 아니라 이름에 달려서 데이터가 바뀌어도 남고, 새 버전을 만들지 않는다. 준 것만 바꾸고 빈 글은 지운다. 어느 버전에도 없는 컬럼은 거부
- `get(name, version=None)`(없으면 최신, 없는 건 `KeyError`)/`resolve_version(name, version=None)`(`None`→최신 번호, 없는 이름·파일이면 `KeyError`)/`since(name, version)`(`(rows_since, {col: since})` — 데이터 버전 이동의 판정 입력)/`latest`/`versions`/`columns`/`names`/`in`
- **`remove_version(name, version)`은 최신을 거부한다** — 다음 `set()`이 비교할 대상이 최신이라서. 누가 그 버전을 쓰고 있는지는 이 store가 모른다(그 판정은 쓰는 쪽을 아는 자리의 몫)
- **로드된 버전은 `WeakValueDictionary`로 공유한다** — 버전은 불변이라 누가 들고 있는 동안은 같은 객체를 돌려주고(같은 버전에 묶인 Experimenter 여럿이 사본을 따로 들지 않음), 아무도 안 들면 GC가 회수한다. 용량 상한·eviction이 없는 이유가 이것 — 붙잡는 건 사용자뿐이다. weakref가 안 되는 타입이면 공유 없이 매번 읽는다

### CodeStore (`_code.py`)
프로젝트가 직접 만든 클래스와 함수의 버전 레지스트리(`project.code`). `{prj}/code/{name}/v{n}.py`뿐이고 db는 없다. 번호 규칙(같은 내용이면 같은 번호, 최신은 못 지움)은 `DataStore`와 같다.

- `set(name, 경로 또는 코드)`/`get`(소스)/`load`(모듈)/`versions`/`latest`/`names`/`list`/`imported_by`/`remove_version`. 프로젝트 쪽은 `code_uses(name, version)`/`update_code(names, dry_run)`/`remove_code_version`
- **버전은 이름 안에 있다** — 정의에 쓴 `project.residual.Residual`은 저장할 때 `project.residual.v1.Residual`이 된다(`pin_spec`/`pin_params`/`pin_definition`). 그래서 새 코드는 새 정의이고, staleness·Trial 동결·Predictor 제거에 코드용 규칙이 따로 없다. 고정하는 자리: `set_grp`/`set_node`, `set_trials`, `set_trial_grp`, `set_collector`, `Trainer.train`, probe와 저장된 코드의 import(`pin_imports`가 소스를 고쳐 쓴다). params에선 `__ref__`/`__callable__`만 이름이고 나머지 문자열은 데이터다
  - `project.`으로 시작하는데 클래스나 함수를 가리키지 않는 이름은 정의할 때 거부한다. probe 안의 버전 없는 `<prj>.code.load()`도 거부한다(기록에 버전이 안 남으므로)
- **Connector의 `processor`만 고정하지 않는다** — 버전 없는 이름은 모든 버전에 맞는다(`same_ref`). 고정하면 새 코드의 Trial이 에러 없이 수집에서 빠진다. `TrialStore.list_trials(processor=)`도 같은 규칙이다
- 새 코드가 이미 있는 정의를 옮기지 않는다. `update_code()`는 워킹카피의 노드·그룹과 Trial 그룹만 옮긴다. Collector는 결과가 지워지므로 `exist='replace'`로 직접
- **import**: `sys.meta_path`의 finder가 `project.X.vN`을 열려 있는 store(`_mounted`, `WeakSet`)에서 찾는다. store는 생성자에서 등록되고, 들고 있는 Project/Experimenter/Trainer/Inferencer가 사라지면 같이 빠진다. pickle도 모듈 이름으로 import하므로 같은 길을 탄다
  - 같은 이름·버전의 내용(그 코드가 import하는 것까지, `_closure`)이 store마다 다르면 `ImportError`. 이미 로딩된 모듈이 새로 연 store와 다르면 `_mount`가 `sys.modules`에서 뺀다 — 안 빼면 틀린 코드를 말없이 쓴다
- **워커**: `ProcessWorker.code`가 `collectors`보다 먼저 대입되어야 한다. unpickle은 대입한 순서대로 진행되고, store가 복원돼야 Collector의 클래스를 import할 수 있다. `Inferencer`의 `code`(`CodeBundle`)가 저장 dict의 첫 키인 이유도 같다
- joblib(loky)이 띄우는 프로세스는 mllabs를 거치지 않아서 프로젝트 코드를 못 찾는다
  - 최상위 `project`도 코드가 든 store가 열려 있으면 이 finder가 맡는다 — 안 그러면 작업 폴더의 `project.py`가 대신 import된다. 열린 코드가 없으면 사용자의 것이 import된다
- 사용처 조회: 정의에선 `__ref__`/`__callable__`과 processor·adapter만 본다(`used_code` — 나머지 문자열은 데이터라서). pickle은 안에 든 문자열만 훑는다(`pickled_code`) — splitter처럼 객체로만 남은 것도 열지 않고 알 수 있다. 폴더가 사라진 Experimenter/Trainer는 건너뛴다(`Runs.stored`)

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

## edges 구조 — DSL 문자열 (`_edge_dsl.py`)
- dict 형태: `{key: dsl_string}` — key는 변수 집합 이름(예: 'X', 'y', 'sample_weight'), 값은 **항상 순수 문자열**
- `edges[key]`는 정의/상속/직렬화/비교 어디서나 문자열 그대로 유지되며, **Processor 실행 시점에 실제 데이터를 대상으로만** lazily 컬럼 리스트로 확장됨(`eval_expr`, `_flow.py.get_data`). `set_grp`/`set_node`는 DSL *구조*(문법 + namespace 참조)만 검증(`validate_edges`)하고 컬럼/schema는 절대 만들어보지 않음
- 문법:
  ```
  expr        := term (op term)*            -- op는 '+'/'-'/'&', 공백으로 양쪽이 분리된 독립 토큰이어야 함
  term        := ('*' | set_literal | pattern) ['@' NAME ['(' ')']]
                  | slice | namespace | '(' expr ')'
  slice       := [INT] ':' [INT]             -- 파이썬 slice, 예: '-1:' == slice(-1, None)
  set_literal := '{' [NAME (',' NAME)*] '}'  -- 명시적 컬럼명 목록
  namespace   := NAME ':' '(' expr ')'       -- NAME은 노드명, 그 노드의 출력을 가리킴
  pattern     := REGEX                       -- re.match 로 컬럼명 매칭
  ```
  - `*`/`set_literal`/`pattern` 뒤에 바로(공백 없이) `@name`/`@name()`을 붙이면 `col.py`에 등록된 column-selector 적용 (예: `*@numeric`, `{a, b}@int`, `A.*@ohe_drop_first`)
  - 값을 직접 명시하지 않은 top-level(namespace 밖) 항목은 DataSource를 가리킴; `name:(...)` 블록은 그 노드의 출력을 가리킴 (namespace는 top-level에서 `+`로만 결합 가능 — `-`/`&`는 namespace 내부/괄호 안에서만)
  - **DataSource 참조는 반드시 명시적 컬럼명 리스트(`{a, b}`)** — 패턴/callable 아님. [[feedback_datasource_edges_explicit_vars]]
- 그룹/노드 상속: 자기 값이 `+`/`-`로 시작하면 부모의 이미 resolve된 문자열에 이어붙임(`f"{parent} {own}"`, `-1:` 같은 slice는 제외); 그 외 일반 문자열은 완전히 override(상속 안 함). 자기 값이 없으면(`{}`) 부모 값을 그대로 상속
- 같은 key의 여러 segment(`+`로 연결)는 column 방향으로 concat됨. 한 source의 같은 컬럼은 처음 나온 자리에서 한 번만 쓴다(`_flow._select_inputs` — 학습과 추론이 공유)

### Edge DSL 관련 함수 (`_edge_dsl.py`)
- `parse(dsl_string)` → AST (`Star`/`SetLiteral`/`Pattern`/`Namespace`/`BinOp`/`slice`)
- `eval_expr(node, data, processor=None)`: AST를 실제 `data`(`DataWrapper`, `get_columns()`/`select_by_dtype()` 노출)에 대해 평가 → 컬럼명 리스트. `data`에서 `columns`를 내부적으로 유도하므로 호출부는 컬럼 리스트를 따로 넘기지 않음
- `validate_edges(dsl_string, pipeline)`: 구조만 검증(문법 + namespace가 존재하는 노드를 가리키는지) — 컬럼/schema는 절대 건드리지 않음
- `iter_segments(dsl_string)` → `(node_name, expr)` 이터레이터 (top-level `+` 체인 분해)
- `referenced_nodes(dsl_string)` → 참조하는 노드명 집합 (`None`=DataSource 포함)
- `unparse(node)` → AST를 다시 DSL 문자열로 렌더링

## col.py — `@name` column-selector 레지스트리
- `col_selector(*processor_classes, name=None)` 데코레이터로 등록. 모든 selector는 동일 시그니처 `(data, processor=None) -> mask` — `data`는 이미 패턴 등으로 좁혀진 후보 컬럼만 담은 `DataWrapper`
- `processor_classes`가 지정되면 해당 processor 타입에서만 유효(`resolve_selector`가 불일치 시 ValueError); 비워두면(`()`) processor 없이도 사용 가능
- `name=`으로 등록 키를 함수명과 다르게 지정 가능 (파이썬 builtin과 겹치는 `float`/`int`/`string` 등에 사용)
- **`ohe_drop_first`** (OneHotEncoder 전용), **`subset_poly`** (PolynomialFeatures 전용, degree/interaction/bias 일관된 전체 조합으로 스냅)
- **dtype 기반 builtin selector** (processor 불필요, `data.select_by_dtype(kind)` 사용): `@numeric`, `@categorical`, `@binary`(bool dtype만), `@float`, `@int`, `@string`
  - DataSource 최상위(`*@numeric` 등)에 바로 걸면 schema에 없는 raw 컬럼(id/target/sample_weight 등)까지 포함될 수 있어 위험 — 이미 확정된 노드 출력 namespace 안에서 쓰는 게 안전

## exist 파라미터 (set_grp, set_node, set_collector)
- `'diff'` (default, set_grp/set_node): 제공된 파라미터가 기존과 다를 때만 업데이트, 동일하면 skip
- `'skip'` (set_collector default): 이미 존재하면 무시하고 반환
- `'error'`: 이미 존재하면 에러
- `'replace'`: 기존 객체를 무조건 업데이트

### set_grp 업데이트 동작 (중요)
`exist='diff'`에서 변경이 감지되면 **제공된 모든 값으로 전체 필드를 대입**한다.
`None`/빈 값은 그대로 `None`/`{}`으로 덮어쓰므로, **유지하려는 필드도 반드시 명시**해야 한다.
```python
# 잘못된 예 — processor/edges/method가 None으로 덮어써짐
p.set_grp('scale', params={'with_std': False})

# 올바른 예
p.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
          method='transform', edges={'X': '{' + ', '.join(cols) + '}'},
          params={'with_std': False})
```
[[feedback_pipeline_direct_reference]]: `p`가 스코프에 있으면 `p.set_grp`/`p.set_node`를 직접 호출 (`e.pipeline.set_grp`처럼 우회하지 않음)

## Pipeline 버전 — build가 곧 publish
**프로젝트당 파이프라인은 하나**다 — 이름으로 여러 개를 두지 않는다. 실제로 필요한 것은
"이전 정의를 참조한다"이고, 그건 이름이 아니라 버전이 답할 일이다.

```
                     ┌── build() ──► published (v0, v1, v2, ... 전부)
PipelineBuilder ─────┤              저장됨 = published. 강등 없음
(워킹카피, 편집 가능)  └── draft() ──► draft
                                    번호 없음, 채택 불가, 저장 안 됨
```

**상태는 둘뿐이다 — `draft`와 `published`.** `archived`는 없다. 저장됐다는 것이 곧
published라서 `versions` 테이블에 status 컬럼도 없다(행의 존재가 전부). draft는
저장 경로를 안 타므로 애초에 테이블에 나타날 수 없어서, 이 구분은 **런타임에만** 있다.

- **v0는 프로젝트 생성 시점에 published로 심긴다**(`Project._seed_base_version`). "아직 파이프라인이 없다"를 **부재가 아니라 실제 행 하나**로 표현한 것 — 덕분에 `load_pipeline()`이 빈손으로 돌아오는 경우가 없고, 아무것도 정의하기 전에도 Experimenter/Trainer가 채택할 것이 있다(채택 가능한 건 published뿐이므로 이게 없으면 안 된다)
- **`build()`가 버전을 발급한다.** 정의가 직전 버전과 같으면 새로 찍지 않고 **그 번호를 그대로 준다**(`PipelineBuilder._version` → `_same_definition`). 그래서 **버전은 정의가 바뀔 때 정확히 한 번 생기고**, 별도 publish 행위가 없으며, **채택 가능한 것은 전부 자기 번호를 말할 수 있다**. 손 안 댄 빌더를 빌드하면 v0가 그대로 나온다 — 정의한 게 없으니 바뀐 것도 없다
  - **같은 정의인지는 `diff_from`만으로 판정할 수 없다**(`_same_definition`이 DataSource 비교를 더하는 이유). `diff_from`은 "어떤 아티팩트를 지워야 하나"를 답해서 **노드 이름만** 돌려주는데, 아무 노드도 읽지 않는 schema 변경은 stale을 안 만들면서도 엄연히 다른 정의다. 이걸 빼면 노드 없이 schema만 있는 파이프라인은 처음 찍힌 버전에서 영영 못 벗어난다
  - **비교 대상은 최신 하나뿐이다 — 의도된 것이다.** 워킹카피를 예전 정의로 되돌려 빌드하면 옛 버전과 내용이 같은 새 번호가 생기는데, "정의가 바뀔 때 버전이 생긴다"는 규칙에 어긋나지 않고(되돌린 것도 변경이다) 깨지는 것도 없다(staleness는 내용 비교라 아티팩트가 그대로 산다)
  - **db 없는 빌더**(`PipelineBuilder()`, `copy()`가 만드는 사본 포함)는 발급할 곳이 없어 `build()`가 `ValueError`다. 스냅샷이 필요하면 `draft()`
- **`draft()`는 `build()`와 같은 스냅샷을 등록 없이 낸다**(`version=None, status='draft'`). 정의를 *보기* 위한 것 — `Project.stale_nodes`가 "지금 편집한 걸 채택하면 뭘 잃나"를 묻는 데 쓴다. 묻는 행위가 커밋이 되면 안 되므로. 채택은 불가: 번호가 없으면 그걸로 돈 실행이 무엇에 대한 것인지 말할 수 없고, Trial/Predictor를 대조할 대상도 없다
- **강등이 없어서 pickle된 status가 영구히 정확하다.** `publish()`가 pickle 뜨기 전에 `status = PUBLISHED`를 박고, 그걸 뒤집는 호출이 없다 — 이미 내준 사본을 갱신할 방법이 없으므로 강등 가능한 상태를 두면 객체가 거짓말을 하게 된다. 상태를 둘로 줄인 이유 중 하나가 이것
- **삭제는 최신만 불가**(`Project.remove_pipeline_version`). 최신이 곧 "번호를 안 주면 이것"이라, 지우면 다음 `set_experimenter`가 조용히 다른 정의를 채택한다. 그 외 버전은 자유 — 지워도 그걸로 돌린 것은 안 깨진다(각자 `pipeline.pkl` 사본을 가짐)
- **publish는 built Pipeline과 빌더를 둘 다 저장**한다(`v{n}.pkl` / `v{n}_builder.db`). `build()`가 grp 상속을 해소해버려서 built 스냅샷은 편집 가능한 정의로 되돌아올 수 없기 때문 — 되돌리기 기능도, 빌더 스냅샷을 읽는 메소드도 아직 없고 파일만 남겨 그 문을 열어둔 것(정의 행만 옮긴 별도 db. 읽을 땐 `PipelineBuilder(path, 'v1_builder').copy()` — 직접 `build()`하면 버전 번호가 1부터라 같은 디렉토리의 `v1.pkl`을 덮는다)
  - `versions`엔 **번호만** 있다. 파일 위치는 번호와 `pipeline.db`가 있는 디렉토리로 계산한다(`_version_files`) — 그래서 프로젝트를 옮기거나 복사해도 자기 파일만 읽고 지운다

**게이트는 두 층이다.**
- **채택**: `Experimenter.set_pipeline`/`Trainer.set_pipeline` 둘 다 `require_published_pipeline` —
  거부하는 건 draft 하나뿐이고, **어느 버전이냐는 안 따진다**. 옛 버전이 최신만큼 잘 답하고
  강등된 것도 없으니, 옛 정의로 평가한 Predictor를 학습하려면 그 버전을 채택하면 된다.
  예전엔 Experimenter가 아무 status나 받았다(편집 중인 정의로 실험하는 게 실험의 목적) —
  그 근거는 아래 실행 게이트가 생기면서 무너졌다. 채택한 draft는 대조할 번호가 없다.
- **실행**: `exp()`/`train()`이 Trial/Predictor의 `pipeline_version`을 채택 버전과 대조 →
  다르면 `ValueError`. ("Trial/Predictor 버전 스탬프" 섹션)

## Staleness — 두 Pipeline 버전을 비교한다
정의 변경 플래그(serial 류)가 아니라 **버전 간 구조 비교**로 판정한다. 판정 지점은 `set_pipeline()` **한 곳**이고, `build()`/`train()`은 "디스크에 있는 건 유효하다"를 전제할 수 있다. 이 방식의 부산물로 **자기가 읽지 않는 노드를 고쳐도 Trial이 유지된다**(전역 플래그로는 이 구분이 안 됨).

**`Pipeline.diff_from(old)`** — DataSource에서 위상 순서로 내려가며:
1. 이름이 old에 없으면 → stale
2. 정의(`_definition_of` = `processor/method/adapter/params/edges`)가 다르면 → stale
3. 정의는 같아도 **읽는 노드 중 하나가 stale이면** → stale (하위 전파가 위상 순서에서 자동으로 나옴)
4. old에는 있는데 지금 없는 이름 → stale (아티팩트 청소용)
5. DataSource schema/targets가 바뀌면 → 전부 stale

- **판정 시점은 `set_pipeline` 하나지만, 그 답은 채택 전에 미리 볼 수 있다** — `Experimenter.stale_nodes(pipeline)` / `Project.stale_nodes()`. `set_pipeline`이 그 메소드를 호출해서 지우므로 미리보기가 실제와 어긋나지 않는다. 사후 조회가 없는 게 아니라 **사후엔 답할 대상이 없다**(판정 즉시 지워짐)
- **Trial은 지우지 않고 표시만 한다**: 결과와 이력은 그 버전에 대한 기록으로 남고, stale 노드를 읽거나 직접 읽는 DataSource 컬럼이 schema에서 달라진 Trial은 **재현 불가**가 된다(`Experimenter.stale_trials(pipeline)`이 미리보기이자 `set_pipeline`이 쓰는 판정). 아래 "Trial 재현 가능 상태" 섹션. 이와 별개로 버전 스탬프가 다른 Trial은 새로 돌릴 fold가 있으면 거부된다(`ValueError`) — 돌리려면 그 버전을 채택하거나 새 이름으로 저작
- **Trial 자신의 재정의도 감지하지 않는다**: `Experimenter._make_jobs`는 (버전 대조를 통과한 뒤엔) 오직 `experiment_hist`의 fold별 status만 본다 — 재정의된 trial이 이미 `'built'`면 조용히 스킵되므로, 다시 돌리려면 `remove_trial_result(name)`을 직접 호출. 다만 성공 이력이 있는 이름의 재정의는 `Project.set_trial`이 막는다
- **Predictor는 제거된다**: 바뀐 노드나 컬럼을 읽는 Predictor는 자기 모델을 만든 입력이 사라진 것이라, 채택이 그걸 남겨둘 수도 없고 다시 만들 수도 없다 → 정의·모델·이력을 디스크에서 지운다. 미리 물으려면 `Trainer.stale_predictors(pipeline)`. Trial/Predictor를 별도 클래스로 둔 판단이 실제로 갈라지는 지점
  - **`reset_nodes`와는 반대 동작이다** — 그쪽은 정의가 그대로라 같은 모델이 다시 나오므로 `init`으로 복귀시킨다
  - 남은 Predictor는 `_restamp_predictors`가 새 버전으로 옮긴다(아티팩트가 살아남았다 = 읽는 노드가 두 버전에서 동일 정의)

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

## 데이터 바인딩
데이터 버전은 **Pipeline 버전과 무관한 별개 축**이다. Experimenter/Trainer는 생성 시점에
`(data_name, data_version)` 하나에 묶이고 그 둘을 자기 meta에 남긴다 — 그 디렉토리의 아티팩트는 전부 그 버전에 유효한 것이고, 이력은 각 행이 자기 버전을 말한다.

- **바인딩된 버전은 덮어써지지 않는다** — `datasets.set(name, df)`는 새 버전을 만들 뿐이고, 이미 묶인 Experimenter/Trainer는 계속 자기 버전을 읽는다. 그래서 데이터 변경이 실행 중인 것에 새어 들어가지 않는다(`Pipeline` 채택과 같은 원칙)
- 묶인 버전은 지울 수 없다(`Project.remove_data_version`이 `data_bindings()`로 거부)
- **데이터셋 이름은 생성 때 고정, 버전은 최신으로만 옮긴다** — 공개된 방법은 `Project.update_data()` 하나이고, 안에서 Experimenter/Trainer의 `_move_data(version)`을 부른다

- **이력 행은 자기가 실제로 돈 데이터 버전을 남긴다** — `experiment_hist`/`node_hist`/`collect_hist`의 `data_version`. tracker(`TrialHistTracker`/`NodeInfoTracker`)가 `pipeline_version`과 같은 자리에서 그 실행 시점의 `self.data_version`을 찍는다. 기록이지 게이트가 아니다— 판정은 버전을 옮길 때 하고(`reproducible`), 살아남은 행은 다시 쓰지 않으므로 옛 버전을 그대로 말한다. 데이터셋 *이름*은 안 찍는다(실행 하나에 고정이라 experimenter 이름/디렉토리에서 나옴). Collector 자신의 데이터 버전도 안 찍는다(정의 행에 있고, 바꾸는 `exist='replace'`가 이력을 지움)

### 데이터 버전 이동 — `since`만 보고 판정한다
판정 지점은 이동하는 순간 하나고(`set_pipeline`과 같은 자리), **옛 데이터를 읽지 않는다** — `DataStore.since(name, version)` → `(rows_since, {col: since})` 두 개를 비교할 뿐이다. `data_stale(version)`이 미리보기이고 `_move_data`가 그걸 호출해서 처리하므로 둘이 갈라질 수 없다.

1. **split 입력**(`split_inputs_changed`, `_pipeline.py`): `rows_since`가 다르거나 `splitter_params`가 읽는 컬럼의 `since`가 다르면 → split 재계산 + **전부** 무효. 안 바뀌었으면 기존 split 인덱스를 그대로 새 데이터에 얹는다(재계산하지 않음 — 랜덤 splitter라도 fold가 안 움직인다)
   - 받아들인 근사: splitter가 `X`의 *값*을 읽는 경우는 안 본다(행 정체성과 `splitter_params`만)
2. **노드**(`Pipeline.data_stale_nodes(old, new)`): 위상 순서로, DataSource 세그먼트가 두 버전에서 다른 컬럼 목록으로 풀리거나 그 컬럼 중 하나라도 `since`가 다르면, 또는 stale 노드를 읽으면 stale. 세그먼트 판정은 `data_edges_stale(edges, stale_nodes, old, new)` 하나를 노드/Trial/Predictor가 공유
   - 컬럼 목록 뷰는 `diff_from`의 `_SchemaColumns`를 그대로 쓴다 — 이름 패턴은 풀리지만 dtype selector(`*@numeric`)는 못 풀어서 **stale로 친다**(DataSource 참조는 명시적 컬럼 목록이 관례라 실손해가 적다)
3. **Trial**: 이 Experimenter에서 아직 재현 가능한 것만 본다. 같은 규칙 + **지금 Pipeline에 없는 노드를 읽거나 정의가 사라졌으면 stale**(확인할 수 없으므로). stale이면 재현 불가로 표시하고 결과·이력은 그대로 둔다

- **Experimenter**: `data_stale(version)` → `{'splits', 'nodes', 'trials'}`. `_move_data`는 `check_data_compatibility`와 새 split 계산을 **먼저** 통과해야 아무것이든 바꾼다(Trainer도). fold/flow는 split이 같아도 새 데이터로 다시 만들고(새 scope라 캐시도 안 섞인다), Collector의 attach 상태(`_experimenter`)를 비운다 — `ProbToLabel`처럼 `on_attach`에서 Experimenter 데이터를 캐싱하는 게 "같은 객체면 재계산 안 함"으로 옛 값을 쓰지 않게
- **Trainer**: `data_stale(version)` → `{'splits', 'nodes', 'predictors'}`. 영향받는 Predictor는 **`init`으로** 돌아간다(정의는 그대로라 다시 학습할 수 있다). 노드 캐스케이드는 `_reach_of` 그대로. split 입력이 바뀌면 `split_indices`를 재계산해 저장
- **`Project.update_data(experimenters=True, trainers=False, dry_run=False)`**: 관리 중인 것들을 각자 자기 데이터셋의 최신으로. 이미 최신이면 건너뜀. **전부의 호환성을 먼저 확인한 뒤에** 옮긴다(중간에 하나가 실패해 절반만 옮겨지지 않게). 반환은 `{'experimenters': {name: {from, to, splits, nodes, trials}}, 'trainers': {name: {from, to, splits, nodes, predictors}}}`. Trainer가 기본 제외인 이유는 `publish_pipeline`과 같다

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

## Lazy resolution: processor / adapter / params (edges DSL과 동일한 지연 원칙)
- `set_grp`/`set_node`는 `processor`/`adapter`/`params`를 **스펙 형태만 검증하고 절대 resolve/instantiate하지 않는다** — 실제 값으로의 변환은 전부 사용 시점(`_node_processor.py`)으로 미룸
- **산 객체는 정의 시점에 `TypeError`로 거부된다** (`_validate_processor`/`_validate_adapter`/`_validate_params`, `_pipeline.py`). 에러 메시지가 써야 할 ref 형태를 그대로 안내함
- **processor**: `"module.ClassName"` **문자열만** (클래스 객체 거부). 실제 클래스로 resolve되는 유일한 지점은 `_node_processor.py`의 `resolve_processor()` 호출. `Connector`, `_describer.py`, `needs_gpu`(GPU 판정)는 전부 이 문자열을 그대로 다룸
  - **클래스를 허용하면 안 되는 이유**: `Connector.match`는 `spec.processor`를 **문자열 그대로 비교**하므로, 클래스로 정의된 노드는 문자열 ref로 설정한 Connector와 **영영 매칭되지 않는다** — 에러 없이 collector가 조용히 아무것도 수집하지 않음. `serialize_value`가 클래스를 `{"__type__":"class"}`로 저장하고 리로드 시 클래스로 되돌리므로 재시작해도 해소되지 않음
- **adapter**: `None` / `"module.ClassName"` 문자열 / `{"__ref__":...,"__params__":{...}}` dict — 인스턴스 거부. `resolve_node_adapter(processor, adapter_spec)`(`adapter/__init__.py`)가 사용 시점에 resolve
- **params**: 순수 데이터(스칼라/numpy 스칼라/list/tuple/dict)와 ref spec만 허용 — `{'__ref__':...}`(예: ColSelector, `mllab_sampler`)/`{'__callable__':...}`(예: metric 함수). `__params__` 안을 포함해 중첩 값까지 재귀 검증하며 에러가 경로(`params['a']['b'][0]`)를 표시함. Trial/Predictor도 생성자에서 같은 검증을 한다. `_executor._process()`가 `resolve_ref_values()`로 해제
- **왜**: (1) `mllabs.nn.NNClassifier`처럼 무거운 import(TensorFlow)를 유발하는 processor/adapter가 파이프라인 "정의" 시점에 로드되는 걸 방지 — 실제 `build`/`exp` 실행 시점까지 미뤄짐. (2) 파이프라인 전체가 직렬화 가능해짐(declarative config 방향). (3) diff 비교가 raw spec 비교라 인스턴스 `__eq__` 신뢰성 이슈가 없음
- **테스트**: string-ref로 참조돼야 하는 더미 processor 클래스는 `tests/mock.py`에 모아둔다 — `tests/`엔 `__init__.py`가 없어 pytest가 bare module(`import mock`)로 수집하므로 `processor='mock.DummyStage'`식으로 참조 가능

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

## Adapter 인터페이스
- `get_params(params, logger)`: 모델 생성 파라미터
- `get_fit_params(data_dict, params, logger)`: fit 파라미터 — base: X/y를 `unwrap()` 후 반환
- `get_process_data(data)`: `process()` 입력 데이터 변환 — base: `unwrap(data)`
  - `LightGBMAdapter`: polars→pandas 변환 (LightGBM polars 미지원); `early_stopping` dict 수락 → 내부에서 `lgb_early_stopping` 콜백으로 변환 (params에 콜백 인스턴스를 넣을 수 없으므로 이 dict 형태가 유일한 지정 방법)
  - `CatBoostAdapter`: `_catboost_supports_polars()` (>=1.3.0) 기반 분기 — 구버전이면 polars→pandas (`get_fit_params`도 동일 적용)
- **`eval_set`의 sample weight**: `sample_weight` edge가 있으면 train 쪽은 원래도 `fit_params['sample_weight']`로 갔지만, `eval_mode`(`'valid'`/`'both'`)가 만드는 `eval_set`의 validation 쪽은 지금까지 weight가 안 실렸다 — `valid_data['sample_weight']`를 아무도 안 읽었기 때문. 이제 셋 다 읽는다
  - **LightGBM/XGBoost**: `eval_set`과 같은 순서의 weight 리스트 — `ModelAdapter._eval_weight_list(train_w, valid_w, eval_mode)`(`_base.py`, 두 어댑터 공유)가 `'valid'`→`[valid_w]`, `'both'`→`[train_w, valid_w]`로 위치를 맞춰 만든다. 한쪽만 있으면 없는 자리는 `None`(그 eval_set만 uniform weight — 자리를 비우면 `eval_set`과 길이가 어긋나므로 그대로 유지). 양쪽 다 없으면 파라미터 자체를 안 만든다(`eval_sample_weight`/`sample_weight_eval_set`, 기존 무weight 동작과 100% 동일). LightGBM은 `fit_params['eval_sample_weight']`, XGBoost는 `fit_params['sample_weight_eval_set']`
  - **CatBoost**: 별도 weight 파라미터가 없다 — weight는 `Pool`에 귀속된 속성이라, train/valid 중 하나라도 weight가 있으면 `eval_set` 전체를 `Pool(X, y, weight=w)`(`w=None`도 허용, uniform) 리스트로 통일하고, 아무 쪽도 없으면 지금처럼 plain tuple 그대로 둔다(불필요하게 Pool을 안 만듦)
  - **`NNAdapter`(`mllabs.nn`)도 같은 공백을 갖고 있었다** — "mllabs.nn 패키지" 섹션 `fit`의 `eval_sample_weight` 참조
- `result_objs`: `{name: (callable, mergeable_bool)}`
- **`stack_evals_result(evals_result)`(`_base.py`)**: `{split: {metric: [iteration별 값]}}` → 하나의 stacked Series. XGBoost/LightGBM/CatBoost/NN 네 어댑터의 `_get_evals_result`가 전부 이걸 쓴다
  - **한 split 안에서 metric 곡선 길이가 달라도 된다** — 각 곡선을 `pd.Series`로 감싸므로 iteration 인덱스로 정렬되고 짧은 쪽은 NaN으로 패딩됨. (`pd.DataFrame({metric: list})`로 만들면 `ValueError: All arrays must be of the same length`) 실제 사례: CatBoost `eval_metric='AUC'` + early stopping에서 loss와 AUC의 기록 길이가 어긋남
  - **`.stack()` 뒤의 `.dropna()`는 명시적이어야 한다** — 패딩된 자리를 남길지 떨굴지가 pandas 버전에 따라 달라서, 기본값에 기대면 같은 코드가 환경에 따라 다른 모양을 낸다. 떨구는 쪽으로 고정: CatBoost는 AUC를 validation에만 기록해서 `(iter, 'AUC', 'learn')`이 전 iteration NaN인데, 이게 남으면 `ModelAttrCollector.get_attrs_agg`의 groupby/mean에 섞여 들어간다
  - 빈 `evals_result`는 빈 Series
- `__eq__`: `type(self) is type(other) and self.__dict__ == other.__dict__`
- `__hash__`: `id(self)` — set/dict 키로 사용 가능
- **adapter 지정 방식** (`set_grp`/`set_node`의 `adapter=`): `"module.ClassName"` 문자열 / `{"__ref__": ..., "__params__": {...}}` / `None`만 허용(**인스턴스는 `TypeError`**) — **저장 시점엔 resolve 안 함**, `_node_processor.py`가 인스턴스 생성 시 `resolve_node_adapter(processor, adapter)`로 resolve
  - `resolve_node_adapter(processor, adapter_spec)`: `adapter_spec` 있으면 `resolve_instance(adapter_spec)`, 없으면 `get_adapter(processor)`(processor 클래스명 기반 디폴트 — 문자열이면 `rpartition('.')[-1]`로 bare/`"module.ClassName"` 둘 다 처리, 클래스/인스턴스면 `.__name__`/`.__class__.__name__`)
  - GPU 판정은 `needs_gpu(spec)`(`adapter/__init__.py`) 하나다 — 노드/Trial/Predictor 모두 job 생성 시점에 이름당 1회 판정해 `Job.need_gpu`에 박아 넣는다(executor 쪽엔 GPU 판정 캐시가 없다 — job 리스트가 이미 분류돼 있음)
  - **GPU 파라미터 주입도 같은 판정을 쓴다** — 각 어댑터의 `get_params`는 `gpu_id_list`가 있고 `get_gpu_usage(params) != GPU_NO`일 때만 `inject_gpu_id`를 부른다. CPU로 판정된 job도 GPU를 가진 프로세스에서 돌 수 있어서(단일 프로세스, 유휴 GPU 워커) 프로세스에 GPU가 있다는 것만으로는 근거가 안 된다
  - GPU를 받았는데 `need_gpu`인 job이 하나도 없으면 `_common.note_unused_gpu`가 `logger.info`로 알린다(기본 로거는 `warning`을 화면에 안 보여줘서)
- **CPU 스레드 분배(`n_threads`)**: `_execute_multi`가 `가용 코어 // 워커 수`(최소 1)를 `ProcessWorker`에 넘기고, `get_params(..., n_threads=)`로 어댑터에 닿는다. LightGBM/XGBoost는 `n_jobs`, CatBoost는 `thread_count`에 넣되 **사용자가 스레드 수를 (별칭으로라도) 지정했으면 안 건드린다**. 워커마다 전 코어를 잡으면 서로 밀어내 수십 배 느려지기 때문. 단일 프로세스는 `None` — 라이브러리 기본값 그대로. `get_fit_params`에는 안 넘어간다
- **레지스트리** (`adapter/__init__.py`): `MODEL_ADAPTERS`(모델명→인스턴스), `get_adapter(model_or_name)`. `NNAdapter`는 TF를 top-level import하므로 **지연 로드** — `_LAZY_ADAPTERS`(`NNClassifier`/`NNRegressor`)로 first-use 시 인스턴스화·캐시, 모듈 `__getattr__`로 `NNAdapter` 심볼 노출 → `import mllabs`가 TF를 끌어오지 않음

## Sampler (`sampler/` 패키지)
- **Sampler** (`_base.py`): 기본 클래스 — `sample(fit_params) → fit_params` 인터페이스
- **ImbLearnSampler** (`_imblearn.py`): imblearn `fit_resample` 래퍼
  - `__init__(sampler)`: imblearn sampler 인스턴스 주입
  - `sample(fit_params)`: `fit_params['X']`/`['y']`로 `fit_resample` 호출 후 X, y 교체하여 반환
  - `sample_weight`가 있으면 sampler의 `sample_indices_`로 같이 고른다. 행을 새로 만드는 sampler(SMOTE류)는 그 속성이 없고 새 행의 weight를 알 수 없으므로 `ValueError`
- 사용법: node `params`에 `mllab_sampler` 키로 Sampler ref 지정 → `_node_processor`가 fit/fit_process 전에 `sample()` 호출; estimator에 전달 전 키 제거

## 보조 모듈
- **_data_wrapper.py**: DataWrapper (wrap/unwrap/squeeze/mean/mode/simple) — pandas/polars/cudf/numpy 통합
  - **cuDF는 일부만 지원한다** — 래퍼와 XGBoost는 되지만, cuDF가 numpy로의 자동 변환을 막아서 scikit-learn/LightGBM/CatBoost, scikit-learn metric을 쓰는 `MetricCollector`, 내장 processor(`detect_kind`가 거부)는 실패한다
  - **`wrap()`은 멱등** — 이미 `DataWrapper`면 그대로 반환. `unwrap()`이 native에 대해 멱등인 것과 대칭이고, 덕분에 `Experimenter`/`Trainer`가 native든 wrapped든 받을 수 있음
  - `PolarsWrapper.get_columns()`: `pl.DataFrame`이면 `.columns`, `pl.Series`이면 `.name` 반환
  - `select_by_dtype(kind)`: `'category'|'numeric'|'int'|'float'|'str'|'bool'`에 해당하는 컬럼명(numpy는 정수 offset) 리스트 반환 — `col.py`의 `@numeric` 등 dtype selector가 쓰는 primitive
  - `get_dtypes()` → `{col: dtype 문자열}`
  - **`diff_from(old)`** → `{'rows_changed', 'added', 'removed', 'changed'}`: 데이터 버전 비교의 primitive(#151). 값으로 비교한다(해시 없음)
    - 행: 래퍼 종류가 다르거나 행 수가 다르거나 인덱스가 다르면(순서 포함, pandas/cudf만 — polars/numpy는 인덱스가 없어 행 수만) `rows_changed`. 그때 `changed`는 공통 컬럼 전부
    - 행이 같으면 컬럼마다 dtype 문자열 → 값 순으로 비교. 같은 자리의 NaN/null은 같은 값으로 본다(numpy object 배열만 예외 — `equal_nan`이 안 돼서 NaN이 있으면 변경으로 잡힌다, 보수적인 쪽)
    - 래퍼별로 구현하는 건 `get_dtypes`/`_same_column`/`_same_index`(기본 `True`)뿐이고 판정 순서는 base 한 곳
  - 벡터화 원칙: pandas는 `isna()`+`where()`+문자열 벡터 연산(Python 루프 금지), polars는 `map_elements` 금지하고 `when/then/otherwise`+native expression, numpy object 배열은 `np.vectorize`
- **_edge_dsl.py**: edges DSL 파서/평가기 — 위 "Edge DSL" 섹션
- **_serialize.py**: ref 기반 직렬화/해석
  - `serialize_value`/`deserialize_value` (JSON 왕복), `_obj_to_ref`/`_ref_to_obj`. 튜플과 문자열이 아닌 키를 가진 dict는 `{"__type__": ..., "__items__": [...]}`로 적어서 그대로 돌아온다. 모든 store의 params/adapter가 이걸 쓴다
  - `same_value(a, b)`: 정의의 값 비교("PipelineBuilder" 섹션)
  - `resolve_processor(x)`: `"module.ClassName"` str → 클래스, else passthrough
  - `resolve_instance(spec)`: str→인스턴스(기본값) / `{__ref__, __params__}`→`cls(**params)` / else passthrough
  - `resolve_ref_values(value)`: params 값 재귀 해석 — `{"__callable__": "mod.fn"}`→**호출 안 하고** 그 객체 참조(metric_func 등), `{"__ref__": ..., "__params__": {...}}`→인스턴스화, 문자열/스칼라는 그대로. `set_grp`/`set_node`/`set_collector`의 params에 적용
- **_project_store.py**: `ProjectStore` — `{project}/project.db`, `experimenters(name PK)`/`trainers(name PK)` **이름 목록만**. 등록/해제는 `Project.set_*`/`remove_*`가 함 — 직접 생성한 Experimenter/Trainer는 어느 색인에도 안 들어간다. 그게 곧 "이 프로젝트 소속인가"라서, "그 경로가 찼는가"(`stored_at`)와는 **다른 질문**이다
- **_directory_store.py**: `DirectoryStore(path)` — Experimenter/Trainer **하나 전용** db. 행이 하나뿐이다. `ExperimenterStore`(`{path}/__exp.db`)와 `TrainerStore`(`{path}/__trainer.db`)는 파일 이름, 테이블, 컬럼만 정한다. `open(path)` → `(store, meta)`(없으면 만들지 않고 `KeyError`), `fetch`/`set(column, value)`/`load_splits`, `save_pipeline`/`load_pipeline`(`_common`에 위임)
  - **`save(meta, splits=None)`은 한 트랜잭션이다** — split 인덱스가 `data_version`의 행을 가리키므로 둘이 따로 저장되면 안 된다
  - Trainer 쪽은 splitter가 없을 수 있고(그때 `split_indices`는 `None`), `title`이 **없음**(다른 Trainer와 비교할 일이 없어 라벨이 불필요)
- **_common.py**: Experimenter/Trainer 공용 — `require_built_pipeline`, `require_published_pipeline`(양쪽 공용 채택 게이트 — draft만 거부), `resolve_common_status`, `save_pipeline(path, pipeline)`/`load_pipeline(path)`(`{path}/pipeline.pkl`, 없으면 `None`), `error_payload`, `utc_now()`(ISO-8601 UTC, 초 단위 — `CollectHist.collect_date`/`node_hist`·`experiment_hist`의 `recorded_at`이 공유하는 시점 포맷), `select_hist`/`delete_hist`(세 이력 테이블의 필터 조회·삭제. `info`는 여기서 JSON을 푼다)
- **_describer.py**: desc_spec, desc_pipeline, desc_node, compare_specs
- **_logger.py**: BaseLogger, DefaultLogger (start/update/end_progress, adhoc_progress, rename_progress)
- **col.py / _connector.py / collector/ / filter/ / adapter/ / processor/**: 해당 섹션 참조
- **filter/**: DataFilter, RandomFilter(n/frac/random_state), IndexFilter(index)
- **processor/**: CatConverter, CatPairCombiner, CatOOVFilter, FrequencyEncoder, TypeConverter, CrossFitTransformer (`ColSelector`는 `_pipeline.py` 소속)
  - **범주 이름은 값에서만 정해진다**(`_util.py`의 `category_label`/`pandas_labels`/`polars_label_expr`, `CatConverter`/`CatOOVFilter`/`CatPairCombiner` 공용): 정수값 float은 `'1'`, NaN은 결측. pandas는 결측 하나로 정수 컬럼이 float이 되므로, dtype을 따라가면 train의 `'1'`이 test에서 `'1.0'`이 된다. pandas `CatConverter`만 fit 때 정수였던 컬럼을 정수 범주로 유지한다(`int_columns_`)
  - pandas 경로는 행이 아니라 범주에 대해서만 문자열을 만들고 코드로 매핑한다
  - `CatPairCombiner`: pair(2) → N-way 그룹 조합으로 확장. `pairs` 요소를 N개 컬럼 인덱스/이름 그룹으로 지정 가능
  - `TypeConverter`: 모든 컬럼을 지정 타입(`str`/`int`/`float`)으로 변환. pandas: `astype`, polars: cast, numpy: `astype`. `get_feature_names_out` 지원
  - `CrossFitTransformer`: sklearn-compatible stacking meta-feature 생성기
    - `__init__(estimator, cv=5, method='predict_proba', stratified=True)`
    - `fit_transform`: CV로 OOF 예측 생성 + 전체 데이터로 full estimator fit
    - `fit`/`fit_transform`은 `sample_weight=None`을 명시적으로 받는다 — full model엔 그대로, CV 모델엔 `train_idx`로 잘라 넘긴다. `sample_weight` edge가 있는 노드에서 어댑터가 넘기는 값이고, `**fit_params`로 받아 버리면 weight 없이 학습된다
    - fold의 train에 없는 클래스는 `predict_proba`면 확률 0으로 자리를 맞추고, 그 외 점수 method면 `ValueError`(중립값이 없음). 모든 행이 정확히 한 번 검증되지 않는 cv도 `ValueError`
    - `stratified`는 회귀 estimator나 연속형 y에선 무시된다(`check_cv`)
    - `transform`: full estimator로 예측 (fit_transform 이후)
    - 출력 컬럼명: `{estimator_class_lower}_{class}` (predict_proba) / `{estimator_class_lower}_pred` (predict)
    - 노드로 사용 시 Experimenter는 OOF, Trainer/Inferencer는 full model 경로로 동작
  - polars 설치 시: PolarsLoader, ExprProcessor, PandasConverter 추가
    - `PolarsLoader`: CSV가 아닌 `read_method`는 파일의 타입을 그대로 두고 부호 있는 정수와 실수만 좁힌다
    - `ExprProcessor`: `dict_expr` 값이 문자열이면 `pl.sql_expr`로 해석 — params는 순수 데이터만 받으므로 노드에선 이 형태만 가능
  - `_dproc.py`(`mllabs.processor`에서 공개): `get_type_df` (수치형만 f32/i32/i16/i8 판정), `get_type_pl`, `get_type_pd`, `merge_type_df`
    - 타입 판정은 `_type_kind` 하나, pl/pd는 이름표만 다르다. 결측 있는 정수는 값이 정확히 담기는 가장 작은 쪽: Float32(≤2^24) → Float64(<2^53) → nullable Int64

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

## 저장 구조
**Project가 경로를 소유한다.**
```
{project.path}/
  project.db                        # ProjectStore — experimenters(name PK) / trainers(name PK) / vars(name PK, columns).
                                    # 이 프로젝트가 무엇을 관리하나(멤버십). 나머지는 각자 디렉토리에
  trials.db                         # trials + experiment_hist
  issues/{id}/issue.md              # Issues — 머리말 + 본문 + 노트 + 결론. 첨부는 {id}/files/
  project.md                        # Project.describe — 제목 + 설명
  ../{폴더 이름}_content/           # Content — content.json + {절 이름}.md. 프로젝트 폴더 옆(git에 남긴다)
  findings/{id}.md                  # Findings — 머리말(결론·상태·태그) + 본문
  artifacts/{id}/v{n}/              # Artifacts — record.json + files/. 제목은 {id}/artifact.json
  probes/{name}/{n}/                # Probes — code.py + record.json + files/
  jobs/{n}/                         # mllabd의 작업 기록 — job.json + log.txt
  data/                             # DataStore — 이름별 버전 데이터셋. 각자 디렉토리엔 이름+버전만
    data.db                         #   versions(name, version, ...) / columns(name, version, col, ...)
    {name}/v{n}.pkl                 #   버전마다 하나

  code/{name}/v{n}.py               # CodeStore — 직접 만든 모듈, 버전마다 하나

  pipeline/                         # 프로젝트당 하나
    pipeline.db                     # PipelineBuilder 노드/그룹 정의(= open 버전) + refs(node, src)
                                    #   + versions(version PK)
                                    #   status 컬럼 없음 — 행이 있으면 published,
                                    #   draft는 여기 안 온다
    v{n}.pkl                        # 버전별 빌드 결과 Pipeline — 채택용
    v{n}_builder.db                 # 그 버전을 낸 정의의 사본 — built 스냅샷은 grp가 해소돼
                                    #   편집 가능한 정의로 돌아올 수 없으므로 별도로 남긴다

  exp/{name}/                       # Experimenter — 이름이 곧 식별자, 디렉토리 하나로 자족
    __exp.db                        # ExperimenterStore — 이 Experimenter 전용.
                                    #   experimenter(name PK, data_name, data_version, title,
                                    #                pipeline_version, splitters BLOB, change_id)
    __lock                          # 작업 lock (trainers/{name}/에도 있다)
    pipeline.pkl                    # 이 Experimenter가 채택한 Pipeline 사본
    collectors/                     # 이 Experimenter의 Collectors — 프로젝트 전역 레지스트리는 없다.
                                    #   Collector 데이터가 노드 이름만으로 키잉되므로
                                    #   경로가 Experimenter를 가르는 유일한 수단
      collectors.db                 #   CollectorStore — collectors(name PK, collector,
                                    #     connector, params, path, data_version). params도
                                    #     JSON TEXT — 데이터셋은 DataStore 이름으로 참조
      collect_hist.db               #   CollectHist — 정의(위)와 별도 파일로,
                                    #     CollectorStore는 정의만 갖는다는 경계 유지
      {name}/                       #   Collector가 소유하는 저장 위치 — 데이터만
        metrics.db                  #     MetricCollector (node, idx, inner_idx, split, value)
        {node}/{outer_idx}.pkl      #     StackingCollector / ModelAttrCollector — [inner 결과...]
        {node}/{idx}_{inner_idx}.pkl  #   OutputCollector
    __worker_logs/worker_{i}.log    # 멀티워커가 캡처한 네이티브 출력 (+ master.log)
    __folds/__node_hist.db          # 이 Experimenter의 NodeStore가 소유
    __folds/{outer_idx}/{inner_idx}/{name}/
      obj.pkl                       # processor 객체
      result.pkl                    # fit_transform/fit_predict 출력
      # 여기 있는 건 Pipeline 노드뿐이다 — Trial은 아무것도 안 남긴다.
      # info 파일도 없다: status/definition/edges 등은 전부
      # __node_hist.db(노드) / trials.db의 experiment_hist(Trial)에
      # 있고, NodeStore 자신은 obj.pkl 존재만 안다

  trainers/{name}/
    __trainer.db                    # TrainerStore — 이 Trainer 전용.
                                    #   trainer(name PK, data_name, data_version, pipeline_version,
                                    #           splits BLOB = splitter/splitter_params/split_indices, change_id)
    pipeline.pkl                    # 이 Trainer가 채택한 Pipeline 사본
    __worker_logs/                  # worker_{i}.log(노드) / predictor_{i}.log(Predictor) / master.log
    __node_hist.db                  # 노드용 NodeStore — exp/{name}과 별개 base path
    {split_idx}/0/{name}/           # 노드 obj.pkl / result.pkl
    __predictors/                   # Predictor는 별도 디렉토리
      __node_hist.db                #   Predictor용 NodeStore — 노드 것과 파일명이 같아 분리가 강제됨
      __predictors.db               #   PredictorStore (정의)
      {split_idx}/0/{name}/         #   Predictor obj.pkl / result.pkl

  # Inferencer는 여기 없다 — 프로젝트가 저장을 관리하지 않는다("Inferencer는 프로젝트 밖" 참조)
```
- **Experimenter/Trainer는 각자 `pipeline.pkl` 사본을 소유한다** — 자기 디렉토리만으로 재개 가능한 것이 목적. `pipeline_version`은 **provenance**로만 남는다(이 사본이 어느 버전에서 왔는지)
  - 실제 I/O는 `_common.save_pipeline`/`load_pipeline` 한 곳. 둘 다 자기 store를 통해 부른다
  - `Project.experimenters`/`trainers`가 복원할 때 **버전을 resolve하지 않는다** — 각자 자기 사본을 읽는다. 버전으로 지정하는 건 `set_experimenter()`/`set_trainer()`의 `pipeline_version=`뿐
- **NodeStore는 project 전역이 아니라 Experimenter/Trainer 하나당 하나** — 프로젝트 전역 노드 이력 레지스트리는 없다. `Experimenter.node_store`/`Trainer.node_store`가 생성자에서 자기 base path로 만들어 모든 fold가 공유

## 패키지 정보
- PyPI 패키지명: `ml-labs`, Python 패키지: `mllabs/`, `mllabd/`, 모듈 `mllabs_client.py`
- `pyproject.toml`: setuptools 기반, Python >=3.10
- optional deps: `xgboost`, `lightgbm`, `catboost`, `shap`, `polars`, `tensorflow`, `parquet`, `server`, `all`, `dev`
- 릴리즈: `v*` 태그 push → GitHub Actions (`publish.yml`) → 테스트(3.10/3.11/3.12) → mllabd 화면 빌드 → build → PyPI 자동 배포 (OIDC)

## mllabd (프로젝트 서버)
`mllabd ./prj`(`python -m mllabd`). 조회와 이슈 쓰기는 서버가 직접 하고, 실행은 작업 프로세스에 맡긴다. `mllabs`는 이 패키지를 모른다. 한 프로젝트에 서버는 하나다(`jobs/__lock`).

- **`jobs.py`**(서버 쪽)/**`process.py`**(작업 프로세스): 프로젝트를 연 채로 유지되는 프로세스 하나가 작업을 하나씩 차례로 실행한다. 종류는 `build`/`exp`/`probe` — 전용 명령이 없는 일은 전부 probe로 한다(함수가 열려 있는 `prj`를 받는다)
  - 첫 작업 때 띄우고, 죽거나 `restart()`면 다음 작업이 새로 띄운다. 고친 코드는 재시작해야 반영된다
  - 기록은 `jobs/{n}/job.json` + `log.txt`. 상태는 `queued`/`running`/`done`/`failed`/`stopped`(사용자가 멈춤)/`interrupted`(서버가 끝남). 서버가 시작할 때 남아 있는 앞의 둘은 `interrupted`로 바꾼다
  - 중단은 SIGINT, `STOP_WAIT`초 안에 안 끝나면 프로세스 그룹째 kill(워커까지). 새 세션(`setsid`)이라 터미널의 Ctrl+C는 서버만 받는다. 파이프가 닫히면 스스로 끝나므로 서버가 죽어도 남지 않는다
  - `JobLogger`를 `DefaultLogger`의 공유 인스턴스로 끼운다 — probe 안에서 부른 `prj.exp()`도 진행 상황이 보인다
  - 실행과 프로젝트 코드 쓰기(`/api/code/*`)는 토큰이 있어야 한다(Origin만으로는 안 된다 — 같은 컴퓨터의 다른 사용자가 꾸며낼 수 있어서)

- `app.py`: FastAPI. `open_project`가 `project.db`를 확인한 뒤 `Project`를 연다(`Project(path)`는 없는 경로를 만들어 버리므로, 새로 만드는 건 `mllabd DIR --create`뿐). Experimenter를 열면 데이터셋을 읽으므로 어느 화면도 열지 않는다
  - 핸들러는 전부 `async def` — `Project`를 한 스레드에서만 쓰기 위해서다. `/api/env`(`environment.py`)만 `def`다: `Project`를 안 쓰고 `nvidia-smi`를 기다린다
  - `127.0.0.1`에서만 듣고, 다른 Host와 다른 Origin의 쓰기를 거부한다. 본문의 HTML은 실행하지 않고, 래스터 이미지가 아닌 첨부의 주소는 내려받기만 한다
- 표는 30행 30열까지 보내고(`viewer.py`의 `TABLE_ROWS`/`TABLE_COLUMNS`), 화면에서 고르면 주소의 `rows`/`columns`로 더 받는다(1,000행 300열까지). 터미널에 보내는 `/api/show`는 100행이다
- `viewer.py`: `view_file(path, render)` — 파일 하나를 보여줄 내용(JSON)으로 바꾼다. 이슈·probe·아티팩트의 파일 주소에 `/view`를 붙이면 나온다. 종류(`text`/`table`/`markdown`/`notebook`/`image`/`binary`)만 정하고 꾸미는 건 화면의 몫이다. 노트북의 HTML 출력은 표의 태그와 글자만 다시 써서 내보내고, 표가 아니면 같이 저장된 글자로 대신한다
- `records.py`: Trial·Experimenter·파이프라인·프로젝트 코드·데이터셋·Trainer 조회. 각 store와 `ExperimenterRecords`만 읽는다(`project.experimenters`는 데이터를 읽으므로 쓰지 않는다). `leaderboard`(와 `project.status()`)만 Collector를 조립하고 나머지는 안 한다 — metric 함수의 모듈이 서버에 없어도 화면은 나와야 한다. 참조 하나를 조회로 바꾸는 건 `app.py`의 `SHOWN`이다(종류 → 함수. `Project.resolve`는 Experimenter를 열어서 안 쓴다)
- `__main__.py`: 떠 있는 동안 `{prj}/__server.json`(주소·토큰·pid, 0600)을 둔다. 토큰이 틀리면 401 — 남은 파일이 다른 프로젝트의 서버를 가리켜도 그 답을 쓰지 않게. 읽기는 토큰 없이도 된다(브라우저). 쓰기는 맞는 토큰(명령)이나 같은 Origin(브라우저)이 있어야 한다
- **`mllabs_client.py`**(명령 `mllabs`): 서버에 묻고, 이슈를 쓰고, 작업을 맡기는 터미널 명령. 조회는 모든 종류가 `ls`/`show`를 쓰고, `issue`/`finding`/`code` 아래에는 거기에만 있는 동작만 둔다. 표준 라이브러리만 쓰고 `mllabs`를 import하지 않으며(시작이 느려지므로 패키지 밖의 모듈), 프로젝트를 직접 열지 않는다. `--json`은 서버의 답 그대로, 실패는 stderr와 종료 코드 1
- **`agent/`**: ML Agent의 프롬프트(`agents/ml-agent.md`)와 스킬(`skills/`). `mllabs agent install`이 작업 폴더의 `.claude/`로 복사한다 — 원본은 여기고, 이 저장소의 `.claude/`에 설치된 사본은 git에 없다. 설치한 내용의 해시를 `mllabs-agent.json`에 남겨서, 그 뒤에 사용자가 고친 파일은 `--force` 없이는 덮어쓰지 않는다. 명령을 바꾸면 여기 적힌 명령도 고친다(`tests/test_agent_files.py`가 이름만 확인한다)
- `frontend/`: React + Vite + Mantine(JSX, 해시 라우팅), 화면 언어는 영어. `npm run build`가 `mllabd/static/`에 쓴다 — git에는 없고 패키지에는 들어가므로, 소스로 쓸 땐 한 번 빌드해야 한다
  - 차트는 `visuals.js`의 `VISUALS`에 이름으로 등록한다 — 이름, 받는 설정, 처음 설정, ECharts option을 만드는 함수. 하나 더하면 화면의 선택 목록에도 나온다. ECharts는 `Chart.jsx`에서만 import해서 차트를 처음 열 때 불러온다
  - 파이프라인 그래프의 자리는 `graphLayout.js`가 정한다 — 가로는 노드의 깊이, 세로는 그룹마다 따로 쓰는 구역이라 그룹의 네모에는 그 그룹의 노드만 들어간다. 상위 그룹은 빌드한 Pipeline에 없어서 서버가 `v{n}_builder.db`에서 읽는다
  - 표의 행·열 수를 고르는 건 `Sized.jsx` 하나가 맡는다. 화면 하나의 에러는 `App.jsx`의 `Boundary`가 받아서 메뉴는 남는다
  - 파일 주소로 가는 링크는 어느 화면에 있든 `FileWindow.jsx`가 클릭을 받아 창으로 연다. `download`가 붙은 링크는 그대로 내려받는다. 코드는 `Source.jsx`로 그리고, highlight.js는 코드를 처음 보일 때 불러온다
  - 글에 펼친 결과는 설정(표/차트 선택, 차트 설정)을 숨기고 그린다. `ChartSettings.jsx`의 스위치 하나가 finding·이슈·콘텐츠에 같이 적용되고 `localStorage`에 남는다. probe 화면은 언제나 설정을 보인다
- `markdown.py`: 모든 글을 HTML로 바꾸는 `render` 하나. `$...$`/`$$...$$`는 `<code class="math">`로 내보내고 `formulas.js`가 KaTeX로 그린다(수식이 있을 때만 불러온다). 못 읽는 수식은 코드로 남는다. markdown-it 플러그인을 쓰지 않는 이유는 글이 숫자로 끝나면 맨 앞의 수식을 놓쳐서다
- 테스트는 `tests/test_mllabd.py`(API와 `mllabs` 명령), `tests/test_jobs.py`(작업 프로세스). 화면은 `frontend/test/`를 `npm test`(Node 내장 러너)로 돌린다 — 외부 패키지는 맞다고 보고 직접 짠 계산만 확인하며, CI에 브라우저는 없다. 그래서 확인할 계산은 JSX와 패키지를 import하지 않는 `.js`(`refs.js`, `format.js`, `visuals.js`, `graphLayout.js`)에 둔다

## mllabs.nn 패키지
- `NNClassifier`, `NNRegressor`: sklearn-compatible TF/Keras 기반 추정기
  - pandas `Categorical` / polars `Categorical`/`Enum` dtype 자동 감지 → embedding 자동 생성
  - `embedding_dims`: `{col: dim}` dict로 per-column override
  - `head`: head factory 클래스 (default=`SimpleConcatHead`), `head_params`: head factory에 전달할 kwargs dict
  - `hidden`: `DenseHidden` 인스턴스 또는 dict (kwargs로 전달) 또는 None(기본값)
  - `fit(X, y, eval_set=None, callbacks=None, sample_weight=None, eval_sample_weight=None)`: constructor callbacks + fit callbacks + early stopping 순서로 합산
    - **`eval_sample_weight`**: `eval_set`의 (유일한) validation 쪽 weight — `_make_tf_dataset`이 `sample_weight`가 있으면 `(inputs, target, weight)` 3-tuple `tf.data.Dataset`을 만들고, Keras `Model.fit`은 `validation_data`로 받은 데이터셋이 3-tuple이면 val_loss/val_metrics에 그대로 적용한다. LightGBM/XGBoost의 `eval_sample_weight`/`sample_weight_eval_set`처럼 위치 리스트가 아니라 **배열 하나**인 이유는 NN의 `eval_set`이 애초에 항목 하나뿐이라서(그 셋엔 있는 `'both'`처럼 train을 두 번째 eval_set으로 넣는 개념 자체가 없음)
    - **`validation_fraction>0`(명시적 `eval_set` 없이 자동 분할)일 때도 같은 문제가 있었다** — `_split_val`이 `sample_weight`를 `train_idx`로만 슬라이스하고 `val_idx` 쪽은 버렸다. 이제 `sw_val`도 같이 잘라 `val_ds`에 넣는다. 이건 어댑터의 `valid_data`와 무관한, `NNEstimator` 자체의 train-pool 자동 분할 기능이라 별개 경로다
  - `random_state`: 검증 분할·셔플에 더해 weight 초기화·dropout까지 고정(`_seeded`). `set_random_seed`가 전역이라 numpy/python 상태는 fit 뒤에 되돌리지만 TF 전역 seed는 남는다
  - `best_epoch_`: early stopping이 찾은 epoch(쓰지 않았으면 마지막 epoch)
  - 문자열 범주의 결측은 `[UNK]`로 바꿔 넣어 `StringLookup`의 OOV 자리로 간다
  - `evals_result_`: `{'train': {metric: [...]}, 'valid': {metric: [...]}}` (history 저장)
  - Pickle: `__getstate__`/`__setstate__` — weights만 저장, `col_info_` 기반 architecture 재빌드
- 컴포넌트: `SimpleConcatHead`, `FTTransformerHead`, `DenseHidden`, `LogitOutput`, `BinaryLogitOutput`, `RegressionOutput`
  - `FTTransformerHead`: Feature Tokenizer + Transformer head
    - cat embedding → d_model projection, cont feature → per-feature learned (w, b) tokenization
    - CLS token prepend + N × FTBlock (pre-LN, MHA + FFN/GELU, residual dropout) → CLS token 반환
    - 파라미터: `d_model=192`, `n_heads=8`, `n_layers=3`, `ffn_factor=4/3`, `attention_dropout=0.2`, `ffn_dropout=0.1`, `residual_dropout=0.0`
- `NNAdapter` (`adapter/_nn.py`): eval_set 전달(+ `valid_data['sample_weight']`가 있으면 `eval_sample_weight`도) + `_ProgressCallback` (epoch 진행률 로깅) + `evals_result` result_obj
