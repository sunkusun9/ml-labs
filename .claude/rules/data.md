---
paths:
  - "mllabs/_data_store.py"
  - "mllabs/_cache.py"
  - "tests/test_data_store.py"
---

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
