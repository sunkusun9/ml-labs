---
paths:
  - "mllabs/_experimenter.py"
  - "mllabs/_runner.py"
  - "mllabs/_records.py"
  - "mllabs/_lock.py"
  - "mllabs/_os_log.py"
  - "tests/test_experimenter.py"
  - "tests/test_run_states.py"
  - "tests/test_operation_lock.py"
---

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

### Runner (`_runner.py`)
Experimenter와 Trainer의 공통 부모 — 데이터 연결(`_bind`), 노드 job 만들기(`_make_node_jobs`), 단일/멀티 실행 선택(`_run_jobs`), 데이터 버전 비교의 공통 부분(`_data_change`). 상속하는 쪽은 `STORE`와 `_flows`(모든 fold의 `TrainDataFlow`)를 정한다.

### Experimenter (`_experimenter.py`)
- **Project 의존성 없음. 주입받는 건 `datastore`와 `cache`** — 생성자: `Experimenter(path, name, datastore, data, data_version=None, sp=, sp_v=, splitter_params=, title=, cache=, trial_store=)`. `datastore`는 자기 `collectors`에도 그대로 넘긴다. store는 `ExperimenterStore(self.path)`로 **자기가 만들고**, Pipeline은 `set_pipeline()`으로만 채택
  - **`data`는 데이터셋 이름**이고 필수다. `data_version=None`이면 `datastore.resolve_version`이 최신으로 확정 → `data_name`/`data_version`/`data`(`wrap(datastore.get(...))`)로 들고 있고 meta에 저장. splitter에는 `unwrap(self.data)`
  - **생성자 = 신규 생성**. split을 다시 계산하고 상태를 새로 씀 → 기존 디렉토리에 대고 부르면 재개가 아니라 처음부터 다시 시작
  - 복원은 **`Experimenter.load_experimenter(path, datastore, cache=None, trial_store=None)`** staticmethod. 데이터셋 이름과 버전은 meta에서 읽으니 넘길 게 `datastore`뿐이다. `{path}/__exp.db`가 없으면 `KeyError` — store를 만들기 **전에** 검사한다(안 그러면 없는 Experimenter의 디렉토리와 빈 db를 만들어놓고 실패함)
  - `Project.set_experimenter(...)`가 하는 일은 경로 + `cache` + ProjectStore 이름 등록 + (버전을 줬으면) `set_pipeline` 뿐
- **이름이 식별자**: 경로는 `{project}/exp/{name}`, `TrialStore` 이력의 키도 이 이름. UUID 없음
- **Pipeline은 객체로 지정** — `set_pipeline(pipeline)`이 이미 로드된 `Pipeline`을 받아 채택하며 **`require_published_pipeline`으로 draft를 거부**(Trainer와 같은 게이트, 버전 제한은 없음). Trial은 버전을 들고 오는데 draft에는 대조할 번호가 없기 때문이다. 이 클래스는 버전으로 파이프라인을 **로드할 방법 자체가 없다**(project 참조가 없음) — 번호로 지정하려면 `Project.set_experimenter(..., pipeline_version=)`. `pipeline_version`은 **property**로 `self.pipeline`에서 읽는다(복사본을 두지 않으므로 어긋날 값이 없음)
  - 채택한 Pipeline은 **실험 디렉토리의 `pipeline.pkl`로 저장되고 `load_experimenter()`가 그걸 다시 읽는다** — Project 없이도 마지막에 채택한 Pipeline이 복원됨. **생성자는 안 읽는다** — `Pipeline.empty()`로 두고 `_save()`가 meta를 기본값으로 덮어쓰므로, 기존 디렉토리에 대고 생성자를 부르면 provenance가 사라진다. `Project.set_experimenter`가 이미 있는 이름을 거부하는 이유
  - **미채택 상태는 `None`이 아니라 `Pipeline.empty()`다** — 파이프라인이 없는 건 결손이 아니라 정상 상태다(Trial은 DataSource를 직접 읽으므로 노드가 하나도 없어도 `exp()`가 돈다). 객체로 말하면 소비자가 전부 분기 없이 맞는다: `build()`는 job이 없고, `topo_order()`는 빈 리스트, `check_data_compatibility`는 공허 통과 — `_require_pipeline()` 같은 게이트가 필요 없다. 프로젝트 안에서는 이게 곧 v0
  - 버전 전환 시 `pipeline.diff_from(self.pipeline)`으로 stale 판정 → `reset_nodes()`로 해당 노드 아티팩트만 제거. Trial은 건드리지 않음("Staleness" 섹션)
    - **단, 지금 것이 비어 있으면 diff를 아예 안 한다**(`if not self.pipeline.is_empty`). 빈 Pipeline은 "아직 아무것도 채택 안 함"이지 "빌드된 게 없음"이 아니다. 반대 방향(실제 → v0)은 정상 판정이라 전부 stale이 맞다
- `cache`(`DataCache`, optional) — `None`이면 캐시 없이 동작. store는 optional이 아니라(자기가 만듦) standalone Experimenter도 meta/splitter/Pipeline이 전부 저장됨
- **`collectors`**: `Collectors({path}/collectors)` — 생성자에서 만들고(생성자가 곧 복원) `node_store`와 같은 자리. Collector가 쓰는 건 전부 노드 이름만으로 키잉되므로 **경로가 두 Experimenter를 가르는 유일한 수단**이다 — 프로젝트 전역 레지스트리면 이름이 겹치는 Trial마다 서로의 결과를 덮어쓴다(무증상, 그리고 하필 비교가 필요한 바로 그 경우에). 대가는 Experimenter 간 비교가 store N개에 대한 읽기가 되는 것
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
  - **행의 부재 / `'error'` / `'empty'`가 전부 같은 쪽**이다 — 셋 다 남은 게 없다는 뜻. 부재만 보면 실패가 조용히 빠진다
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
    - **이름이지 인스턴스가 아니다** — 정의는 주입된 `self.trial_store`에서 꺼낸다. 저작은 `Project.set_trial`, 여기는 실행만. Trial은 프로젝트 소유라, 실행이 등록까지 하면 한 Experimenter가 다른 Experimenter가 쓰는 이름을 조용히 재정의할 수 있다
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
  - **에러 보고가 갈리는 기준은 이력의 주인이다** — 노드 이력은 Experimenter의 `node_hist`, Trial 이력은 프로젝트의 `experiment_hist`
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
  - **`pipeline_version`이 NULL인 경우는 채택 전(`Pipeline.empty()`)뿐이다.** draft는 채택할 수 없고, 프로젝트 안에서는 `set_experimenter`가 곧바로 최신 published(아무것도 빌드 안 했으면 v0)를 채택시켜서 이 상태가 관측되지 않는다 — standalone에서 `set_pipeline` 없이 돌릴 때만 남는다(그때는 Trial 스탬프도 `None`이라 게이트가 공허 통과한다)
  - splitter 객체(`sp, sp_v, splitter_params`)는 ref-직렬화 불가라 컬럼이 아니라 **BLOB**(pickle)
  - **계산된 `split_indices`도 그 BLOB에 같이 있고, 열 때 그대로 쓴다** — seed 없는 splitter는 다시 계산하면 fold가 바뀌어 옛 결과와 섞인다. `_move_data`는 인덱스와 `data_version`을 한 트랜잭션에 쓴다(인덱스가 그 버전의 행을 가리키므로). BLOB에 없으면 다시 계산한다
  - 생성자는 split을 두 번 계산해서 다르면 경고한다 — 저장해도 다시 만들 때는 같은 fold가 안 나오므로. `random_state`를 들여다보지 않는 이유는 직접 만든 splitter와 `RandomState` 객체를 놓쳐서
