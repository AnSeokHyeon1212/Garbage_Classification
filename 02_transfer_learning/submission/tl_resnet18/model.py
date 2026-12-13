"""쓰레기 이미지 12종 분류 — 2단계(전이학습) 제출용: torchvision ResNet18 + 좌우 반전 TTA.

학습: ImageNet 사전학습 resnet18에서 시작해 분류층만 3 epoch(lr 1e-3) → 전체 미세조정 30 epoch(lr 1e-4, cosine).
      코드는 01_coding/tools/train_tl.py, 결과는 01_coding/RESULT/experiments_TL/TL_resnet18/
가중치: 같은 폴더의 weights.pt = TL_resnet18/best.pth (state_dict). 이 파일은 weights=None으로 같은 구조만 만든다.
평가 서버가 호출하는 함수는 load_model, get_transform 두 개다.
"""

import torch
from torch import nn
from torchvision import models, transforms

# 모델 출력 인덱스 순서 (학습 때와 같은 알파벳 순)
CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes", "trash", "white-glass",
]

CACHE_SIZE = 192    # 학습 때 원본을 먼저 192×192로 줄여 저장했다
IMG_SIZE = 128      # 모델 입력 크기 (224가 아니라 학습 때 쓴 128)
MEAN = [0.6448, 0.6212, 0.5932]   # ImageNet 값이 아니라 학습 데이터에서 구한 정규화 통계 (학습 때와 같게)
STD = [0.2607, 0.2642, 0.2837]


def build_model():
    model = models.resnet18(weights=None)                     # 서버는 사전학습 가중치를 받지 않는다
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))  # 마지막 층을 12개 출력으로 교체
    return model


class FlipTTA(nn.Module):
    """원본과 좌우 반전 사진의 확률 평균 → log (softmax 전 logits처럼 쓸 수 있음, 예측·CE 손실 모두 그대로 계산됨)"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        p = (self.net(x).softmax(1) + self.net(x.flip(3)).softmax(1)) / 2
        return torch.log(p.clamp_min(1e-8))


def load_model(weights_path, device):
    net = build_model()
    state = torch.load(weights_path, map_location=device, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    net.load_state_dict(state)
    return FlipTTA(net)


def get_transform():
    # 학습·검증과 같은 전처리: 192×192로 맞춤(비율 무시) → 128×128 → Tensor → 정규화
    # 입력: PIL 이미지 1장(RGB) → 출력: Tensor [3, 128, 128]
    return transforms.Compose([
        transforms.Resize((CACHE_SIZE, CACHE_SIZE)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
