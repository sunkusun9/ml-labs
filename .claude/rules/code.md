---
paths:
  - "mllabs/_code.py"
  - "tests/test_code.py"
---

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
