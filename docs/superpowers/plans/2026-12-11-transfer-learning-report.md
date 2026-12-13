# 전이학습 전후 비교 보고서 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 교수님께 제출할 Word·PDF 보고서(10쪽 안팎). 1단계를 모르는 사람도 이것만 읽고 전이학습 전후의 차이를 이해할 수 있어야 한다.

**Architecture:** 본문은 Markdown 한 파일에 쓰고, 기존 방식대로 pandoc(`docs/report/reference.docx`)으로 Word를 만든 뒤 Word에서 PDF로 바꾼다. 표와 그림의 숫자는 저장된 결과 파일에서 가져온다.

**Tech Stack:** pandoc, matplotlib, PyTorch·torchvision(평가), Word(PDF 변환).

**Spec:** 대화에서 합의한 내용(아래 목차와 Global Constraints). 별도 문서 없음.

## Global Constraints

- 최종 모델은 3모델 앙상블이다: ResNet18 .3 + ConvNeXt-Tiny .4 + EfficientNet-B3 .3, 좌우 반전 TTA. 선택 근거는 검증 1위(val_avg .9763).
- 서버 점수는 3모델을 올려 나온 값을 그대로 쓴다. 단일 모델의 93.33%를 대신 쓰지 않는다.
- TEST는 모델마다 1회. 수치는 결과 파일에서만 인용하고, 없으면 '미확인'으로 적는다.
- "튜닝 없음" = 증강·라벨 스무딩·cosine·2단계 학습·TTA 없음, AdamW 기본값(lr 1e-3, wd 1e-2). 데이터·모델 구성·비율·입력 크기·33 epoch·seed 42는 같다.
- 전이학습 단계에서 학습률 등을 비교 실험했다고 쓰지 않는다. 튜닝은 1단계(R·M·F 시리즈)에서 했다.
- 아스팔트 사진을 제외했다고 쓰지 않는다. 배경 의존을 점검했고 한계로 남았다고 쓴다.
- 이름·학번은 Word·PDF 표지에만 넣는다. 저장소가 공개되어 있으므로 커밋하는 파일에는 넣지 않는다.

## 목차

| # | 제목 | 담을 내용 | 표·그림 |
|---|---|---|---|
| 1 | 한눈에 보는 전이학습 전후 | 과제 한 줄, 1단계 → ResNet18 → 최종의 변화 | 전후 비교 표 |
| 2 | 데이터 | 9개 출처 27,050장, 검증·테스트 5종 | 출처 표, 예시 사진 |
| 3 | 전처리 | 중복 제거 → 잘못된 사진 제외 → 출처 혼합 → 배경 점검 → 크기·정규화 | 순서 표, 전처리 그림 |
| 4 | 사전학습 모델 | ImageNet-1K(약 128만 장, 1,000종), 세 모델의 키워드와 선택 이유 | 모델 비교 표 |
| 5 | 튜닝과 고민 | 1단계: M1~M9, 잘린 사진 문제(50% 자르기 .552), F1~F3+ → 2단계로 옮긴 설정과 새로 정한 설정 → 앙상블 비율 66가지, 흐린 사진 문제 | 튜닝 표, 1단계 요약(1쪽) |
| 6 | 최종 성능 | 검증·TEST 정확도·손실·macro F1, 학습 곡선, 과적합 확인, 혼동행렬 2개, trash 재현율 | 성능 표, 손실·정확도 곡선, 혼동행렬 |
| 7 | 세 조건 비교 | 전이학습 없음 / 전이학습 + 튜닝 없음 / 전이학습 + 튜닝 | test·test_ext·macro F1·서버 표 |
| 8 | 결론과 한계 | 전이학습 효과, 튜닝 효과, 서버 60장의 한계, 흐림·배경 | — |

## Review Focus

1. **학습 손실과 검증 손실을 바로 비교하는 오해:** 학습 손실에는 증강과 라벨 스무딩이 들어가 검증 손실보다 높게 나온다. 그림 설명에 적고, 과적합은 검증 손실의 추세와 정확도 차이로 판단한다.
2. **앙상블에는 epoch 곡선이 없음:** 세 모델의 곡선을 각각 보여 준다.
3. **20%p를 모두 전이학습 효과로 읽는 오해:** 구조·해상도도 다르다고 적고, 같은 128px인 ResNet18 행으로 구분한다.
4. **test_ext의 macro F1:** 9클래스만 있으므로 있는 클래스로만 평균한다고 적는다.
5. **기본값 학습이 크게 실패할 때:** 학습률 1e-3이 원인일 수 있다. 결과를 빼지 않고 그대로 싣되, 여러 설정을 한꺼번에 바꾼 비교라고 적는다.

---

### Task 1: 최종 모델 제출 파일

**Files:** Create `01_coding/submission/tl_ensemble3/model.py`, `weights.pt`

- [ ] `python 01_coding/tools/check_submission.py 01_coding/submission/tl_ensemble3` → 출력 (1, 12), 100MB 미만, val_ext가 sweep 값 .9819와 0.01 이내로 일치
- [ ] (사용자) 서버 제출 → 정확도·손실·출처별·클래스별 결과 전달

### Task 2: 튜닝 없음 모델

**Files:** Modify `01_coding/tools/train_tl.py`(`base` 인자), `01_coding/notebooks/transfer_learning_colab.ipynb`(셀 11~13)

- [ ] 일부 사진·2 epoch로 `train resnet18 base`가 끝까지 실행되고, cfg.json이 `aug=[] / lr=0.001 / scheduler=none / label_smoothing=0.0`
- [ ] (사용자) Colab 셀 1~4, 12, 13 → `report_files.zip` 전달
- [ ] Create `01_coding/submission/tl_ensemble3_base/`: Task 1의 model.py에서 `TTA = False`, 가중치만 교체 → (사용자) 서버 제출 1회

### Task 3: TEST 평가와 그림

**Files:** Create `01_coding/tools/report_test.py`, `docs/report/figures/tl_*.png`

**Interfaces:**
- Produces: `python report_test.py <제출 폴더>` → `01_coding/RESULT/final_test/<폴더 이름>.json`(셋마다 n, accuracy, loss, macro_f1, 클래스별 precision·recall·f1)과 `<폴더 이름>_<셋>_confusion.csv`

- [ ] 결과 파일이 이미 있으면 멈춘다(1회 규칙). macro F1은 정답에 있는 클래스만 평균한다.
- [ ] 자체 점검: 1단계 혼동행렬 `final_test_f3p_s1_confusion.csv`를 같은 지표 함수에 넣으면 accuracy .9119, macro F1 .8944, trash 재현율 .904
- [ ] `tl_ensemble3`, `tl_ensemble3_base`에 1회씩 실행
- [ ] 그림: 세 모델의 손실·정확도 곡선, test·test_ext 혼동행렬

### Task 4: 보고서

**Files:** Create `docs/report/transfer_learning_report.md`, `.docx`, `.pdf`

- [ ] 목차대로 본문 작성 (1~5장은 Task 2·3을 기다리지 않고 먼저 작성)
- [ ] Word → PDF 변환 후 모든 쪽을 이미지로 확인: 글자·표 잘림 없음, 한글 정상, 10쪽 안팎
- [ ] 본문의 모든 수치를 결과 파일과 대조
