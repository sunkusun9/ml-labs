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

## 패키지 정보
- PyPI 패키지명: `ml-labs`, Python 패키지: `mllabs/`, `mllabd/`, 모듈 `mllabs_client.py`
- `pyproject.toml`: setuptools 기반, Python >=3.10
- optional deps: `xgboost`, `lightgbm`, `catboost`, `shap`, `polars`, `tensorflow`, `parquet`, `server`, `all`, `dev`
- 릴리즈: `v*` 태그 push → GitHub Actions (`publish.yml`) → 테스트(3.10/3.11/3.12) → mllabd 화면 빌드 → build → PyPI 자동 배포 (OIDC)
