# 최종 모델 B3로 보고서 수정 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 전이학습 보고서(`docs/report/transfer_learning_report.md` → .docx/.pdf)의 최종 모델을 3모델 앙상블에서 EfficientNet-B3 하나(`01_coding/submission/tl_efficientnet_b3`)로 바꾸고, '튜닝 없음' 비교를 같은 B3 하나로 맞춘다.

**Architecture:** 평가는 기존 `01_coding/tools/report_test.py`(제출 폴더 → json·혼동행렬)를 그대로 쓴다. 그림은 `docs/report/build_tl_figures.py`, 문서는 `docs/report/build_tl_report.py <이름> <학번>`으로 다시 만든다.

**Tech Stack:** PyTorch·torchvision(CPU), pandas, matplotlib, pandoc, Word(PDF 변환).

**Spec:** 이 대화에서 사용자가 정한 내용(2026-12-13): 최종 = tl_efficientnet_b3, 선택 이유는 두 가지를 함께 적는다, 비교안 A(B3 하나끼리). 이전 계획 `2026-12-11-transfer-learning-report.md`를 대체한다.

## Global Constraints

- 최종 모델: `01_coding/submission/tl_efficientnet_b3/` (EfficientNet-B3 224px, 좌우 반전 TTA). 파일 수정 금지.
- 선택 이유는 두 가지를 함께 적는다: ① 우리 테스트에서 3모델 앙상블의 이득이 작았다(Kaggle +0.34%p, 외부 +0.83%p). B3 하나는 가중치 21MB, 앙상블은 95MB에 모델 3개다. ② 서버에서도 B3가 60장 중 56장, 앙상블이 55장을 맞혔다. 처음에는 서버 점수로 모델을 고르지 않기로 했고, 사진 한 장 차이라 우연일 수 있다는 점을 함께 적는다.
- '튜닝 없음' = `TL_efficientnet_b3_224_base` 하나, TTA 없음(증강·라벨 스무딩·cosine·2단계 학습 없음, AdamW lr 1e-3 wd 1e-2, 33 epoch, seed 42). 데이터·입력 크기는 최종과 같다.
- 수치는 결과 파일에서만 인용한다. 서버 값은 `01_coding/RESULT/final_test/server_results.csv`. 없는 값은 '미확인'.
- TEST는 모델마다 1회. `report_test.py`는 결과 파일이 있으면 멈춘다. 이 규칙을 우회하지 않는다.
- 이름·학번은 Word·PDF 표지에만 넣는다(빌드 인자). md·py 등 다른 파일에는 쓰지 않는다. git 커밋·푸시는 하지 않는다.
- 3모델 앙상블 결과(테스트·서버)는 지우지 않고 '시도했지만 고르지 않은 모델'로 남긴다.
- 문체: 지금 보고서의 '-다'체, 쉼표 적게, 굵은 글씨 적게. 1단계를 모르는 교수님이 읽어도 이해되게.

## Review Focus

1. **B3 테스트 수치 두 벌:** 예전 `train_tl.py test` 결과(Kaggle .9768, 외부 .9528, TTA)와 이번 `report_test.py` 결과가 다르면 보고서에 이번 값을 쓰고 차이를 ledger에 적는다(전처리 경로 차이: 서버 방식 256→224 vs 학습 캐시 방식).
2. **서버로 골랐다는 사실을 숨기는 서술:** 이유 ②를 빼거나 흐리면 안 된다.
3. **앙상블 표(표 9)와 5-3절:** 앙상블을 최종이라고 부르는 문장이 남으면 안 된다.
4. **튜닝 없음 서버 칸:** B3 base 서버 값은 아직 없으므로 '미확인'.
5. **남은 '3모델' 언급:** 1·6·7·8장, 그림 1, 표 13·15 캡션.

---

### Task 1: B3 평가 결과 만들기

**Files:**
- Create: `01_coding/submission/tl_efficientnet_b3_base/model.py`, `weights.pt`
- Create(실행 결과): `01_coding/RESULT/final_test/tl_efficientnet_b3{,_val,_base,_base_val}.json`과 `_*_confusion.csv`

**Interfaces:**
- Consumes: `report_test.py <폴더> [val]`, `check_submission.py <폴더>`
- Produces: 위 json 4개 (셋마다 n, accuracy, loss, macro_f1, per_class precision·recall·f1)

- [ ] `tl_efficientnet_b3_base/model.py` = `tl_efficientnet_b3/model.py`에서 TTA만 끈다(docstring에 비교용·튜닝 없음 명시). `weights.pt` = `report_files.zip`의 `TL_efficientnet_b3_224_base/weights_fp16.pt` 복사(압축은 scratchpad `rf/`에 풀려 있음).
- [ ] `check_submission.py tl_efficientnet_b3_base` → 출력 (1, 12), val_ext 정확도가 `experiments_TL/TL_efficientnet_b3_224_base/metrics.json`의 val_ext .9116과 0.01 이내
- [ ] `report_test.py` 실행: b3 val, b3 base val, b3(TEST), b3 base(TEST) — TEST는 각 1회
- [ ] b3 TEST 정확도를 예전 결과(Kaggle .9768, 외부 .9528)와 비교해 보고에 적는다

### Task 2: 보고서와 그림 수정

**Files:**
- Modify: `docs/report/transfer_learning_report.md`, `docs/report/build_tl_figures.py`
- Rebuild: `docs/report/figures/tl_*.png`, `transfer_learning_report.docx/.pdf`

- [ ] 그림 1: 1단계 / ResNet18(튜닝) / B3(튜닝 없음) / B3(튜닝, 최종). 혼동행렬 그림은 `tl_efficientnet_b3_test*_confusion.csv`로
- [ ] 1장 표 1·본문, 5-3절(앙상블은 시도, 최종 아님 + 선택 이유 두 가지), 6장(표 10·12, 혼동행렬 설명, trash 재현율), 7장(표 13 B3 base 기준, 표 15에 앙상블 두 줄의 서버 91.67%·73.33%), 8장 결론·한계
- [ ] 빌드: `python docs/report/build_tl_report.py <이름> <학번>` (이 값은 명령줄에서만)
- [ ] 확인: PDF 모든 쪽 이미지로 보기(잘림·빈 쪽 없음), md의 모든 수치를 결과 파일과 대조, md·py에 이름·학번 0건
