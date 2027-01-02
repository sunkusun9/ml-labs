---
paths:
  - "mllabs/*_store.py"
  - "mllabs/_store.py"
  - "mllabs/_runs.py"
---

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
