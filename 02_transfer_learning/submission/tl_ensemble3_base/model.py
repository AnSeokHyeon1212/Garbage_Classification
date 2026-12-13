"""쓰레기 이미지 12종 분류 — 비교용(전이학습, 튜닝 없음): ResNet18(0.3) + ConvNeXt-Tiny(0.4) + EfficientNet-B3(0.3).

비율은 최종 모델과 같다. 학습 코드는 01_coding/tools/train_tl.py (base 옵션)
가중치: weights.pt = 세 모델의 fp16 state_dict를 합친 것 (이름 앞에 "resnet18." / "convnext." / "b3."). 불러올 때 float32로 되돌린다.
평가 서버가 호출하는 함수는 load_model, get_transform 두 개다.
"""

import torch
from torch import nn
from torchvision import models, transforms
from torchvision.transforms.functional import normalize, resize

# 모델 출력 인덱스 순서 (학습 때와 같은 알파벳 순)
CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes", "trash", "white-glass",
]
TTA = False         # 튜닝 없음: 좌우 반전 평균을 쓰지 않는다
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])                # ConvNeXt·B3 정규화
TRAIN_STATS = ([0.6448, 0.6212, 0.5932], [0.2607, 0.2642, 0.2837])      # ResNet18 정규화 (학습 데이터 통계)


class Ensemble(nn.Module):
    """모델마다 학습 때 크기·정규화로 바꿔 넣고, 확률을 비율대로 평균 → log (softmax 전 logits처럼 쓸 수 있음)"""

    def __init__(self):
        super().__init__()
        n = len(CLASSES)                                   # 서버는 사전학습 가중치를 받지 않는다 (weights=None)
        self.resnet18 = models.resnet18(weights=None)
        self.resnet18.fc = nn.Linear(self.resnet18.fc.in_features, n)
        self.convnext = models.convnext_tiny(weights=None)
        self.b3 = models.efficientnet_b3(weights=None)
        for m in (self.convnext, self.b3):
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)

    def probs(self, x):
        small = normalize(resize(resize(x, [192, 192], antialias=True), [128, 128], antialias=True), *TRAIN_STATS)
        big = normalize(resize(x, [224, 224], antialias=True), *IMAGENET)
        return (0.3 * self.resnet18(small).softmax(1) + 0.4 * self.convnext(big).softmax(1)
                + 0.3 * self.b3(big).softmax(1))

    def forward(self, x):
        p = (self.probs(x) + self.probs(x.flip(3))) / 2 if TTA else self.probs(x)
        return torch.log(p.clamp_min(1e-8))


def load_model(weights_path, device):
    net = Ensemble()
    state = torch.load(weights_path, map_location=device, weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net


def get_transform():
    # 256×256으로 맞춤(비율 무시) → Tensor. 크기·정규화는 모델마다 달라 forward에서 한다
    # 입력: PIL 이미지 1장(RGB) → 출력: Tensor [3, 256, 256]
    return transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
