"""쓰레기 이미지 12종 분류 — 2단계(전이학습) 제출용: torchvision EfficientNet-B3(224px) + 좌우 반전 TTA.

학습: ImageNet 사전학습 efficientnet_b3에서 시작해 분류층만 3 epoch(lr 1e-3) → 전체 미세조정 30 epoch(lr 1e-4, cosine).
      코드는 01_coding/tools/train_tl.py (efficientnet_b3 224), 결과는 Drive experiments_TL/TL_efficientnet_b3_224/
가중치: 같은 폴더의 weights.pt = TL_efficientnet_b3_224/weights_fp16.pt (fp16 state_dict, 웹 업로드 100MB 제한 때문).
        불러올 때 float32로 되돌린다. 이 파일은 weights=None으로 같은 구조만 만든다.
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

CACHE_SIZE = 256    # 학습 때 원본을 먼저 256×256으로 줄여 저장했다
IMG_SIZE = 224      # 모델 입력 크기
MEAN = [0.485, 0.456, 0.406]   # 224 실험은 ImageNet 정규화로 학습했다
STD = [0.229, 0.224, 0.225]


def build_model():
    model = models.efficientnet_b3(weights=None)                     # 서버는 사전학습 가중치를 받지 않는다
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, len(CLASSES))  # 마지막 층을 12개 출력으로 교체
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
    state = {k.removeprefix("module."): v.float() if v.is_floating_point() else v for k, v in state.items()}
    net.load_state_dict(state)
    return FlipTTA(net)


def get_transform():
    # 학습·검증과 같은 전처리: 256×256으로 맞춤(비율 무시) → 224×224 → Tensor → 정규화
    # 입력: PIL 이미지 1장(RGB) → 출력: Tensor [3, 224, 224]
    return transforms.Compose([
        transforms.Resize((CACHE_SIZE, CACHE_SIZE)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
