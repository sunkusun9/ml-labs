---
paths:
  - "mllabs/_project.py"
  - "mllabs/_project_store.py"
  - "mllabs/_runs.py"
  - "tests/test_project.py"
  - "tests/test_two_projects.py"
---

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
