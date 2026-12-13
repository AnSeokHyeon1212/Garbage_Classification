"""전이학습 보고서 그림. 실행: python 02_transfer_learning/report/build_tl_figures.py (결과는 02_transfer_learning/report/figures/tl_*.png)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R, FIG = HERE.parent / "RESULT", HERE / "figures"
S1 = HERE.parents[1] / "01_coding" / "RESULT"   # 1단계 결과
BLUE, ORANGE, GRAY, INK = "#2a6fbb", "#d9772b", "#9aa3ad", "#222222"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, facecolor="white")
    plt.close(fig)


def before_after():
    s1 = json.load(open(S1 / "final_test/final_test_f3p_s1.json", encoding="utf-8"))
    r18 = json.load(open(R / "experiments_TL/TL_resnet18/final_test.json", encoding="utf-8"))
    fin = json.load(open(R / "final_test/tl_efficientnet_b3.json", encoding="utf-8"))
    base = json.load(open(R / "final_test/tl_efficientnet_b3_base.json", encoding="utf-8"))
    names = ["전이학습 없음\n(1단계 최종)", "ResNet18 하나\n(전이학습, 튜닝)", "EfficientNet-B3\n(전이학습, 튜닝 없음)", "EfficientNet-B3\n(전이학습, 튜닝, 최종)"]
    fig, ax = plt.subplots(figsize=(7.8, 3.1))
    x = np.arange(4)
    for off, key, lab, col in [(-.19, "test", "Kaggle 테스트 (2,328장)", BLUE), (.19, "test_ext", "외부 테스트 (360장)", ORANGE)]:
        v = [100 - 100 * a for a in (s1[key]["accuracy"], r18[key + "_tta"]["accuracy"], base[key]["accuracy"], fin[key]["accuracy"])]
        for b, t in zip(ax.bar(x + off, v, .34, color=col, label=lab), v):
            ax.text(b.get_x() + .17, t + .15, f"{t:.1f}%", ha="center", color=INK)
    ax.set_xticks(x, names)
    ax.set_ylabel("오류율 (낮을수록 좋음)")
    ax.set_ylim(0, 14)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "tl_error_rate.png")


def curves(arch):
    d = R / "experiments_TL" / f"TL_{arch}"
    if not (d / "history.csv").exists():
        return print("기록 없음:", d.name)
    h = pd.read_csv(d / "history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for a, k, t in [(ax[0], "loss", "손실"), (ax[1], "acc", "정확도")]:
        for c, lab, col in [(f"train_{k}", "학습", GRAY), (f"val_{k}", "검증 (Kaggle)", BLUE), (f"val_ext_{k}", "검증 (외부)", ORANGE)]:
            a.plot(h.epoch, h[c], color=col, lw=1.8, label=lab)
        a.axvline(3.5, color=GRAY, ls="--", lw=.9)
        a.set(title=t, xlabel="epoch")
        a.grid(axis="y", color="#e8eaed")
        a.set_axisbelow(True)
    ax[0].text(3.8, ax[0].get_ylim()[1] * .97, "전체 학습 시작", fontsize=8.5, color=INK, va="top")
    ax[0].legend(frameon=False, loc="center right")
    save(fig, f"tl_curve_{arch}.png")


def tuned_vs_base():
    """세 모델의 검증 손실: 튜닝 유무 비교 (Kaggle 검증)"""
    E = R / "experiments_TL"
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    for a, (arch, t) in zip(ax, [("resnet18", "ResNet18"), ("convnext_tiny_224", "ConvNeXt-Tiny"), ("efficientnet_b3_224", "EfficientNet-B3")]):
        for d, lab, col in [(f"TL_{arch}_base", "튜닝 없음", ORANGE), (f"TL_{arch}", "튜닝", BLUE)]:
            h = pd.read_csv(E / d / "history.csv")
            a.plot(h.epoch, h.val_loss, color=col, lw=1.8, label=lab)
        a.set(title=t, xlabel="epoch", ylim=(0, .85))
        a.grid(axis="y", color="#e8eaed")
        a.set_axisbelow(True)
    ax[0].set_ylabel("검증 손실 (Kaggle)")
    ax[2].legend(frameon=False, loc="upper right")
    save(fig, "tl_tuned_vs_base.png")


def confusion():
    for s, size, tag in [("test", (6.6, 5.6), "Kaggle"), ("test_ext", (5.6, 4.0), "외부")]:
        d = pd.read_csv(R / f"final_test/tl_efficientnet_b3_{s}_confusion.csv", index_col=0)
        d = d[d.sum(axis=1) > 0]
        rate = d.div(d.sum(axis=1), axis=0).to_numpy()
        fig, ax = plt.subplots(figsize=size)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                if d.iat[i, j]:
                    ax.text(j, i, d.iat[i, j], ha="center", va="center", fontsize=8.5, color="white" if rate[i, j] > .5 else INK)
        ax.set_xticks(range(d.shape[1]), d.columns, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(d.shape[0]), [f"{c} ({n})" for c, n in zip(d.index, d.sum(axis=1))], fontsize=8.5)
        ax.set(xlabel="예측", ylabel="정답 (장수)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        save(fig, f"tl_confusion_{s}.png")


if __name__ == "__main__":
    for a in ["resnet18", "convnext_tiny_224", "efficientnet_b3_224"]:
        curves(a)
    tuned_vs_base()
    before_after()
    confusion()
