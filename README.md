# 쓰레기 이미지 12종 분류: 직접 만든 CNN과 전이학습

쓰레기 사진 한 장을 보고 battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass 가운데 하나로 분류하는 모델을 만든 해커톤 프로젝트입니다. 1단계에서는 사전학습 가중치 없이 CNN을 직접 설계해 처음부터 학습했고, 2단계에서는 ImageNet으로 사전학습된 모델을 가져와 전이학습했습니다. 두 단계 모두 같은 데이터와 같은 평가 방법을 써서 전이학습 전후를 비교했습니다.

## 결과

| 모델 | Kaggle 테스트 | 외부 테스트 | 평가 서버 |
|---|---|---|---|
| 직접 만든 CNN (F3+·S1 앙상블) | 91.19% | 91.11% | 73.33% |
| 전이학습 (EfficientNet-B3) | 97.68% | 95.28% | 93.33% |

Kaggle 테스트 2,328장과 외부 테스트 360장은 우리가 나눈 데이터로, 모델을 정한 뒤 한 번만 평가했습니다. 평가 서버는 대회 측의 비공개 사진 60장입니다.

## 폴더

| 폴더 | 내용 | 보고서 |
|---|---|---|
| [`01_coding/`](01_coding/) | 1단계: 직접 만든 CNN. 데이터 수집·정리, 분할 목록, 학습 노트북, 실험 기록, 제출 파일 | [01_coding/REPORT.md](01_coding/REPORT.md) |
| [`02_transfer_learning/`](02_transfer_learning/) | 2단계: 전이학습. 학습·평가 스크립트, Colab 노트북, 실험 기록, 제출 파일 | [02_transfer_learning/README.md](02_transfer_learning/README.md) |
| [`docs/`](docs/) | 1단계 Word 보고서, 발표 자료, 작업 계획 | |

데이터 분할 목록(`01_coding/RESULT/data_split/`)은 두 단계가 함께 씁니다. 사진 원본과 가중치(`.pt`, `.pth`)는 용량과 이용 조건 때문에 저장소에 없습니다.

## 데이터 출처

9개 출처에서 학습 사진 27,050장을 모았습니다. 각 데이터의 이용 조건은 링크한 페이지를 따릅니다. AI Hub 사진은 재배포가 금지되어 있어 저장소에 넣지 않았습니다.

| 데이터셋 | 어떤 사진인가 | 학습 장수 |
|---|---|---|
| [Kaggle Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) (원본) | 단색 배경 위 물건 | 9,584 |
| [AI Hub 재활용품 분류 및 선별 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71362) | 아스팔트·보도블록 위에서 찍은 사진 | 5,320 |
| [RealWaste (UCI)](https://archive.ics.uci.edu/dataset/908/realwaste) | 매립지의 실제 쓰레기 | 2,887 |
| [Recyclable and Household Waste Classification (Kaggle)](https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification) | 생활 쓰레기 | 2,844 |
| [TrashBusters combined](https://huggingface.co/datasets/TrashBusters/combined)의 TriCascade | 음식·골판지·신문·플라스틱 | 2,645 |
| [Garbage Classification V2 (Kaggle)](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) | 생활 쓰레기 | 1,640 |
| [ShoeSandalBootimages (Hugging Face)](https://huggingface.co/datasets/Andyrasika/ShoeSandalBootimages) | 흰 배경 신발 | 1,631 |
| [TrashBusters combined](https://huggingface.co/datasets/TrashBusters/combined)의 다양한 금속 | 냄비·호일·캔 | 474 |
| [clothing-dataset-small (GitHub)](https://github.com/alexeygrigorev/clothing-dataset-small) | 옷·신발 | 25 |

## 실행

제출 폴더 하나는 `model.py`와 `weights.pt`로 이루어집니다. 평가 서버는 `model.py`의 `load_model(weights_path, device)`와 `get_transform()` 두 함수를 부릅니다. 최종 제출 폴더는 1단계 `01_coding/submission/f3p_s1/`, 2단계 `02_transfer_learning/submission/tl_efficientnet_b3/`입니다.

```bash
python 02_transfer_learning/tools/check_submission.py <제출 폴더>   # 서버와 같은 방식으로 불러 출력 모양과 외부 검증 정확도 확인
python 02_transfer_learning/tools/report_test.py <제출 폴더>        # 테스트 1회 평가 (결과 파일이 있으면 멈춤)
```

학습은 1단계는 `01_coding/notebooks/final_model.ipynb`, 2단계는 `02_transfer_learning/notebooks/transfer_learning_colab.ipynb`를 Colab(GPU)에서 실행합니다.

## 규칙

1단계는 사전학습 가중치 사용 금지, 2단계는 허용입니다. 두 단계 모두 PyTorch·torchvision만 쓰고, 모델은 검증 데이터로 골랐고(2단계 최종 선택에는 서버 점수도 참고했습니다), 테스트는 모델을 정한 뒤 한 번만 평가했습니다.
