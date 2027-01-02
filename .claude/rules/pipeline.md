---
paths:
  - "mllabs/_pipeline.py"
  - "mllabs/_pipeline_store.py"
  - "mllabs/_edge_dsl.py"
  - "mllabs/_describer.py"
  - "mllabs/_serialize.py"
  - "mllabs/col.py"
  - "tests/test_pipeline.py"
  - "tests/test_edge_dsl.py"
  - "tests/test_col.py"
  - "tests/test_definition_rules.py"
  - "tests/test_serialize.py"
  - "tests/test_params.py"
---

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

### compare_specs (`_describer.py`)
여러 `ProcessorSpec`의 공통점/차이점을 분석하는 도구. `{name: spec}`을 받는다 — Trial이면
`{t.name: t.get_spec() for t in trials}`, Pipeline 노드면 `{n: pipeline.get_node_spec(n) for n in names}`.
`compare_nodes`(Pipeline 전용, 모델이 아직 `role='head'` 노드였던 #123 이전 유물)를 대체했다 — **wrapper 없이 하나로 통일**.

- `processor`로 그룹핑 후, 그룹마다 `{'common': {...}, 'diff': {...}}` 반환
- **`method`/`adapter`는 이진(binary)이다** — 그룹 전원이 같으면 `common`에, 하나라도 다르면 `diff`에 `pd.Series`(이름 keyed)로 — **둘 중 정확히 하나에만** 나타난다(둘 다도, 둘 다 아닌 것도 없음)
- **`params`는 key 단위로 갈린다** — 전원 값이 같은 key는 `common['params']`로, 하나라도 다르면 그 key가 `diff['params']`(DataFrame, index=name)의 컬럼이 되어 각자의 값을 담는다
- **`edges`는 `(edge key, source-node segment)` 단위로 갈리는데, DSL 문자열을 원자 단위로 비교한다** — 개별 컬럼명으로 분해하지 않는다. 같은 pipeline_version 안에서는 DSL 문자열이 같으면 반드시 같은 변수셋을 가리키므로(구조가 고정돼 있어서) 문자열 동등비교로 충분하고, `{a,b}`처럼 세트 리터럴로 뭉쳐 쓰면 부분 겹침은 안 잡힌다(`{a} + {b}`처럼 `+`로 쪼개 써야 개별 단위로 잡힌다) — 이건 단순함을 위해 받아들인 근사치다. segment가 그룹 전원 동일하면 `common['edges'][key][source]`(변수 리스트)로 통째로 가고 `diff`엔 컬럼 자체가 안 생긴다; 일부만 겹치면 교집합이 `common`에, 각자의 나머지(교집합을 뺀 것)가 `diff['edges']`(DataFrame, MultiIndex 컬럼 `(key, source)`)에 들어간다
- `params`/`edges`는 `common`/`diff` 양쪽에 **항상 존재**한다(값이 비어있을 수는 있어도 key 자체는 안 빠짐) — `method`/`adapter`처럼 "둘 중 하나에만" 나타나는 게 아니라서, 호출부가 매번 존재 여부를 체크할 필요가 없다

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

## Lazy resolution: processor / adapter / params (edges DSL과 동일한 지연 원칙)
- `set_grp`/`set_node`는 `processor`/`adapter`/`params`를 **스펙 형태만 검증하고 절대 resolve/instantiate하지 않는다** — 실제 값으로의 변환은 전부 사용 시점(`_node_processor.py`)으로 미룸
- **산 객체는 정의 시점에 `TypeError`로 거부된다** (`_validate_processor`/`_validate_adapter`/`_validate_params`, `_pipeline.py`). 에러 메시지가 써야 할 ref 형태를 그대로 안내함
- **processor**: `"module.ClassName"` **문자열만** (클래스 객체 거부). 실제 클래스로 resolve되는 유일한 지점은 `_node_processor.py`의 `resolve_processor()` 호출. `Connector`, `_describer.py`, `needs_gpu`(GPU 판정)는 전부 이 문자열을 그대로 다룸
  - **클래스를 허용하면 안 되는 이유**: `Connector.match`는 `spec.processor`를 **문자열 그대로 비교**하므로, 클래스로 정의된 노드는 문자열 ref로 설정한 Connector와 **영영 매칭되지 않는다** — 에러 없이 collector가 조용히 아무것도 수집하지 않음. `serialize_value`가 클래스를 `{"__type__":"class"}`로 저장하고 리로드 시 클래스로 되돌리므로 재시작해도 해소되지 않음
- **adapter**: `None` / `"module.ClassName"` 문자열 / `{"__ref__":...,"__params__":{...}}` dict — 인스턴스 거부. `resolve_node_adapter(processor, adapter_spec)`(`adapter/__init__.py`)가 사용 시점에 resolve
- **params**: 순수 데이터(스칼라/numpy 스칼라/list/tuple/dict)와 ref spec만 허용 — `{'__ref__':...}`(예: ColSelector, `mllab_sampler`)/`{'__callable__':...}`(예: metric 함수). `__params__` 안을 포함해 중첩 값까지 재귀 검증하며 에러가 경로(`params['a']['b'][0]`)를 표시함. Trial/Predictor도 생성자에서 같은 검증을 한다. `_executor._process()`가 `resolve_ref_values()`로 해제
- **왜**: (1) `mllabs.nn.NNClassifier`처럼 무거운 import(TensorFlow)를 유발하는 processor/adapter가 파이프라인 "정의" 시점에 로드되는 걸 방지 — 실제 `build`/`exp` 실행 시점까지 미뤄짐. (2) 파이프라인 전체가 직렬화 가능해짐(declarative config 방향). (3) diff 비교가 raw spec 비교라 인스턴스 `__eq__` 신뢰성 이슈가 없음
- **테스트**: string-ref로 참조돼야 하는 더미 processor 클래스는 `tests/mock.py`에 모아둔다 — `tests/`엔 `__init__.py`가 없어 pytest가 bare module(`import mock`)로 수집하므로 `processor='mock.DummyStage'`식으로 참조 가능
