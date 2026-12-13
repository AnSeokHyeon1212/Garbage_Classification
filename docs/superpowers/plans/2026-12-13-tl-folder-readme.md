# 전이학습 폴더 분리 · 보고서 10쪽 · README 재작성 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 전이학습 작업을 `02_transfer_learning/`으로 옮기고, 그 안의 `README.md`를 보고서 원본(Word·PDF 10쪽의 원천)으로 만들고, 루트 README를 연구 소개 페이지로 다시 써서 `scratch-cnn`에 커밋·푸시한다.

**Architecture:** 코드는 옮기기만 하고 동작은 바꾸지 않는다. 경로 상수만 고친다(데이터 분할은 1단계와 공유하므로 계속 `01_coding/RESULT/data_split`). 보고서 md는 GitHub에서 읽기 좋게 쓰고, Word용 꾸밈(그림 폭·표 캡션)은 빌드 스크립트가 pandoc 직전에 덧붙인다.

**Tech Stack:** Python(PyTorch·torchvision CPU, pandas, matplotlib), pandoc, Word(PDF 변환), git.

**Spec:** 2026-12-13 대화의 질문 Q1~Q21 답(이 계획의 Global Constraints에 옮겨 적음). 이전 계획 `2026-12-13-b3-final-report.md`의 결과(최종 = tl_efficientnet_b3)를 전제로 한다.

## Global Constraints

- 전이학습 파일만 옮긴다. 1단계 코드·결과(`01_coding/` 나머지), 다른 세션 파일(`01_coding/README.md`, `docs/report/waste_report.*`, `docs/report/report_brief.md`, `docs/report/build_report.py`, `01_coding/notebooks/presentation/`, `01_coding/RESULT/experiments/F3P_S1_ensemble/val_metrics.json`)은 옮기지도 커밋하지도 않는다.
- 새 폴더: `02_transfer_learning/` 아래 `tools/`, `notebooks/`, `submission/`, `RESULT/experiments_TL/`, `RESULT/final_test/`, `report/`(빌드 스크립트·그림·docx·pdf), 그리고 보고서 원본 `README.md`.
- 1단계 보고서: 지금 루트 `README.md` 내용을 `01_coding/REPORT.md`로 옮긴다(내용은 그대로, 링크·그림 경로만 새 위치 기준).
- 새 루트 `README.md`: 연구 소개, 폴더 소개, 성능 표 2줄, 데이터 출처 9개 링크, 실행 방법 몇 줄, 규칙 한 줄. 약 80줄 이내. 성능 표는 정확히 다음 두 줄:
  `| 직접 만든 CNN (F3+·S1 앙상블) | 91.19% | 91.11% | 73.33% |`
  `| 전이학습 (EfficientNet-B3) | 97.68% | 95.28% | 93.33% |` (열: 모델, Kaggle 테스트, 외부 테스트, 평가 서버)
- B3를 고른 이유에 추가: 서버 점수가 같으면(ConvNeXt-Tiny와 B3 모두 93.33%) 가벼운 모델이 낫다고 보았다 — B3 약 21MB·1,071만 파라미터, ConvNeXt 약 53MB·2,783만 파라미터. 기존 이유 두 가지(앙상블 이득 작음, 서버 56 대 55와 그 단서)는 유지.
- Word·PDF는 표지 포함 10쪽 이하.
- TEST는 모델마다 1회. `report_test.py`의 1회 가드를 우회하지 않는다. ConvNeXt는 `report_test.py`로 아직 평가하지 않았으므로 1회 실행한다.
- 이름·학번은 빌드 명령의 인자로만 넘긴다. md·py·csv·json·계획 문서 등 어떤 파일에도 쓰지 않는다. docx·pdf는 커밋하지 않는다(.gitignore에 추가).
- 수치는 결과 파일에서만 인용. 없는 값은 '미확인'(B3 튜닝 없음 서버).
- 커밋은 `scratch-cnn` 브랜치, 푸시는 `origin scratch-cnn`. `main`은 건드리지 않는다. 가중치(.pt)는 이미 gitignore.
- 문체: '-다'체, 쉼표 적게, 굵은 글씨 적게.

## Review Focus

1. **옮긴 스크립트의 기본 경로:** 환경 변수 없이 로컬에서 실행할 때 데이터 분할은 `01_coding/RESULT/data_split`, 결과는 `02_transfer_learning/RESULT/...`를 가리켜야 한다 → Task 1 Step 3의 경로 점검 명령.
2. **노트북 안의 코드 복사본:** `transfer_learning_colab.ipynb` 셀 3·8은 `train_tl.py`·`eval_ensemble.py`를 `%%writefile`로 통째로 담고 있다. 도구 파일만 고치면 둘이 어긋난다 → Task 1 Step 4의 일치 검사.
3. **GitHub에서 보이는 보고서:** `{width=…}`와 `: 표 N.` 같은 pandoc 문법이 GitHub에 글자로 드러나면 안 되고, 그림 경로는 md 파일 위치 기준이어야 한다 → Task 2 Step 5의 링크 검사와 문법 grep.
4. **이름·학번 유출:** 커밋 대상에 0건이어야 한다 → Task 4 Step 2.
5. **10쪽을 맞추려고 근거를 지우는 일:** 결론이 기대는 수치(표 1·13, 선택 이유, 한계)는 남긴다 → Task 2 Step 3 목록.

---

### Task 1: 전이학습 파일 옮기기

**Files (git mv가 아니라 이동 — 모두 untracked):**
- `01_coding/tools/{train_tl,eval_ensemble,report_test,check_submission}.py` → `02_transfer_learning/tools/`
- `01_coding/notebooks/transfer_learning_colab.ipynb` → `02_transfer_learning/notebooks/`
- `01_coding/submission/tl_*` (6개) → `02_transfer_learning/submission/` (`__pycache__` 제외)
- `01_coding/RESULT/experiments_TL/` → `02_transfer_learning/RESULT/experiments_TL/`
- `01_coding/RESULT/experiments/TL_resnet18/` → `02_transfer_learning/RESULT/experiments_TL/TL_resnet18_local/` (예전 로컬 실행 기록, 그대로 보존)
- `01_coding/RESULT/final_test/{tl_*,server_results.csv}` → `02_transfer_learning/RESULT/final_test/` (1단계 파일 `final_test*`, `*_f3p_s1*`은 남긴다)
- `docs/report/{build_tl_figures,build_tl_report}.py`, `docs/report/figures/tl_*.png`, `docs/report/transfer_learning_report.{docx,pdf}` → `02_transfer_learning/report/` (그림은 `report/figures/`)
- `docs/report/transfer_learning_report.md` → `02_transfer_learning/README.md`

**Interfaces:**
- Produces: 같은 명령이 새 경로에서 동작한다. `python 02_transfer_learning/tools/report_test.py <제출 폴더> [val]|check`, `python 02_transfer_learning/tools/check_submission.py <제출 폴더>`, `python 02_transfer_learning/report/build_tl_figures.py`, `python 02_transfer_learning/report/build_tl_report.py <이름> <학번>`

- [ ] **Step 1:** 파일을 옮긴다(위 목록). 옮긴 뒤 원래 자리에 남은 전이학습 파일 0개.
- [ ] **Step 2:** 경로 상수 수정. `train_tl.py`: 기본 `TL_OUT` = `02_transfer_learning/RESULT/experiments_TL`(데이터 루트·분할·캐시는 그대로 저장소 루트·`01_coding/RESULT/data_split`·`external_data`). `report_test.py`: 분할·`test_ext_clean.csv` 등은 `01_coding/RESULT/data_split`, 1단계 점검 파일은 `01_coding/RESULT/final_test/final_test_f3p_s1_confusion.csv`, 출력은 `02_transfer_learning/RESULT/final_test`. `eval_ensemble.py`·`check_submission.py`는 저장소 루트 계산만 확인. 빌드 스크립트 두 개: 결과·그림·md 경로를 새 위치로, `reference.docx`는 `docs/report/reference.docx` 그대로. docstring의 사용 예 경로도 바꾼다.
- [ ] **Step 3: 경로 점검**
  Run: `python 02_transfer_learning/tools/report_test.py check` → `지표 점검 통과`
  Run: `python 02_transfer_learning/tools/check_submission.py 02_transfer_learning/submission/tl_efficientnet_b3` → `출력 (1, 12) OK`, val_ext `0.9719`(±0.002)
  Run: `sys.argv = ["train_tl.py", "train", "resnet18"]`로 두고 `importlib`로 `train_tl.py`를 불러 `OUT`, `SPLIT`, `CACHE`를 출력하는 짧은 python → 각각 `02_transfer_learning/RESULT/experiments_TL/TL_resnet18`, `01_coding/RESULT/data_split`, `external_data/cache/192`로 끝남
  Run: `python 02_transfer_learning/report/build_tl_figures.py` → 오류 없이 `tl_*.png` 생성
- [ ] **Step 4: 노트북 동기화.** 셀 3·8의 `%%writefile` 본문을 새 `train_tl.py`·`eval_ensemble.py`와 같게 만든다. 검사: 노트북 셀 본문(첫 줄 `%%writefile` 제외)과 파일 내용이 공백까지 같음을 python으로 비교해 `same True` 두 번.
- [ ] **Step 5:** `.gitignore`에 `02_transfer_learning/report/*.docx`, `02_transfer_learning/report/*.pdf` 추가. `git check-ignore` 로 두 파일이 무시되는지 확인.

### Task 2: 보고서 수정과 10쪽 축소

**Files:**
- Modify: `02_transfer_learning/README.md`, `02_transfer_learning/report/build_tl_report.py`, `02_transfer_learning/report/build_tl_figures.py`(그림 크기만 필요 시)
- Create(실행 결과): `02_transfer_learning/RESULT/final_test/tl_convnext_tiny.json`, `tl_convnext_tiny_test{,_ext}_confusion.csv`

**Interfaces:**
- Consumes: Task 1의 새 경로 명령
- Produces: GitHub용 md 문법 — 그림은 `![그림 N. 설명](상대경로)`만, 표 캡션은 표 바로 다음 줄 `*표 N. 설명*`. 빌드 스크립트가 pandoc 전에 ① `*표 N. …*` 줄을 `: 표 N. …`로 ② 그림마다 `WIDTH = {"파일 이름": "cm", …}` 사전의 폭을 `{width=…}`로 ③ 맨 위 `# 쓰레기 이미지 분류: 전이학습 전후 비교` 제목 줄을 지운다(표지 제목과 중복).

- [ ] **Step 1:** `python 02_transfer_learning/tools/report_test.py 02_transfer_learning/submission/tl_convnext_tiny` (1회). 결과가 표 15의 97.85%·96.11%와 다르면 새 값으로 고치고 보고에 적는다.
- [ ] **Step 2:** B3 선택 이유 문단에 Global Constraints의 '가벼운 모델' 이유를 넣는다. ConvNeXt와 비교하는 문장은 이 이유와 이어지게 한 번만 쓴다.
- [ ] **Step 3: 축소(표지 포함 10쪽 이하).** 지우거나 줄이는 것: ResNet18·ConvNeXt 학습 곡선 그림, 그림 2·3 크기, 표 6을 핵심 4줄(반전·회전, 30→60 epoch, 라벨 스무딩, 128→160px), 표 14를 B3 한 열(또는 본문 문장), 표 15에서 1단계 기본 모델·ConvNeXt 줄(ConvNeXt는 본문 한 문장). 그래도 넘치면 중복 서술을 줄인다. 남길 것: 표 1, 표 13, 표 10·12, 혼동행렬 2개, B3 학습 곡선, 그림 9, 선택 이유, 8장 한계 목록. 표·그림 번호를 다시 매기고 본문 참조를 맞춘다.
- [ ] **Step 4:** Produces의 GitHub 문법으로 md를 바꾸고 빌드 스크립트에 변환 ①②③을 넣는다. 변환 결과에 `{{`나 `*표`가 남지 않음을 assert.
- [ ] **Step 5: 검사**
  Run: md의 모든 `](경로)`가 `02_transfer_learning/` 기준으로 존재하는지 python으로 확인 → `missing 0`
  Run: `grep -c "{width\|^: 표" 02_transfer_learning/README.md` → `0`
- [ ] **Step 6: 윤문.** humanize-korean light 경로 1회(quick-rules 기준, 보수 강도, 표·캡션·수치·제목 불변). 윤문 전후 숫자 목록과 표·제목 줄이 같음을 python으로 확인하고 `verify_gates.py` exit 0.
- [ ] **Step 7: 빌드와 확인.** `python 02_transfer_learning/report/build_tl_report.py <이름> <학번>` → `pdfinfo` Pages ≤ 10. 모든 쪽을 `pdftoppm`으로 그려 보고 잘림·빈 쪽 없음. 바뀐 수치를 결과 파일과 대조한 목록을 보고에 적는다.

### Task 3: 1단계 보고서 이동과 새 루트 README

**Files:**
- Create: `01_coding/REPORT.md` (지금 루트 `README.md` 내용)
- Modify: `README.md` (새로 씀)

- [ ] **Step 1:** 루트 `README.md`를 `01_coding/REPORT.md`로 복사하고 상대 링크·그림 경로를 새 위치 기준으로 고친다(`01_coding/...` → `...`, `docs/...` → `../docs/...` 등). 본문 내용은 바꾸지 않는다.
- [ ] **Step 2:** 새 루트 `README.md` 작성. 순서: 제목과 연구 소개(3~4문장: 12종 쓰레기 분류, 1단계 사전학습 금지·직접 설계, 2단계 전이학습 허용, 두 단계 비교) → 성능 표(Global Constraints의 두 줄, 표 아래 한 줄: Kaggle 테스트 2,328장·외부 테스트 360장·평가 서버 60장) → 폴더 소개(`01_coding/` 직접 만든 CNN과 `REPORT.md`, `02_transfer_learning/` 전이학습과 `README.md`, `docs/` 1단계 Word 보고서·발표, `external_data/` 등 저장소에 없는 것) → 데이터 출처 9개(지금 README 표의 링크 그대로) → 실행 방법(제출 폴더 = `model.py`의 `load_model`·`get_transform` + `weights.pt`, 점검·평가 명령 두 줄, 가중치는 저장소에 없음) → 규칙 한 줄.
- [ ] **Step 3: 검사.** 세 md(`README.md`, `01_coding/REPORT.md`, `02_transfer_learning/README.md`)의 모든 상대 링크 대상이 존재 → `missing 0`. 루트 README 줄 수 ≤ 80. 성능 표 수치가 `02_transfer_learning/RESULT/final_test/tl_efficientnet_b3.json`, `server_results.csv`, `01_coding/RESULT/final_test/final_test_f3p_s1.json`과 일치.

### Task 4: 커밋과 푸시

- [ ] **Step 1:** 커밋 대상만 `git add`: `.gitignore`, `README.md`, `01_coding/REPORT.md`, `02_transfer_learning/`(docx·pdf·.pt·`__pycache__` 제외 — gitignore로 걸러짐), `docs/superpowers/plans/2026-12-1*-*.md` 중 이 세션 계획 3개(`2026-12-11-transfer-learning-report.md`, `2026-12-13-b3-final-report.md`, 이 파일).
- [ ] **Step 2: 검사.** `git diff --cached --name-only`에 Global Constraints의 다른 세션 파일·docx·pdf·.pt 0건. `git diff --cached | grep -c "<이름>\|<학번>"`(실제 값으로 실행, 명령 기록에 남기지 않도록 변수로) → `0`.
- [ ] **Step 3:** 커밋 2개: ① `Transfer learning: move to 02_transfer_learning, B3 final report` ② `README: project overview; stage-1 report moved to 01_coding/REPORT.md`. 메시지 끝에 세션 attribution 줄.
- [ ] **Step 4:** `git push origin scratch-cnn` → 성공 출력 확인.
