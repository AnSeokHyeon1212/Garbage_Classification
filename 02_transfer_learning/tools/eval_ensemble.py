"""전이학습 모델 앙상블: ResNet18(128) · ConvNeXt-Tiny(224) · EfficientNet-B3(224).
각 모델을 학습 때 전처리 그대로 돌려 확률(좌우 반전 TTA)을 구하고, 반영 비율을 0.1 간격으로 모두 바꿔 본다.

python eval_ensemble.py val    # 검증: 비율 조합별 val·val_ext·val_hard·50% 자르기·흐림 → weight_sweep.csv
python eval_ensemble.py test   # 확정 후 1회: weight_sweep.csv 1등 비율로 TEST·test_ext (결과 파일이 있으면 멈춤)
선택 기준은 val_avg, 같으면 50% 자르기, 그래도 같으면 모델 수가 적은 쪽 (TEST·서버 점수로 고르지 않는다).
가중치: TL_OUT/TL_<모델>[_224]/weights_fp16.pt (없으면 best.pth), 결과: TL_OUT/ensemble/
"""
import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

HERE = Path(__file__).resolve().parent
OUT_TL = Path(os.environ.get("TL_OUT") or HERE.parent / "RESULT" / "experiments_TL")
OUT = OUT_TL / "ensemble"
MODELS = {"resnet18": ("resnet18", False), "convnext": ("convnext_tiny", True), "b3": ("efficientnet_b3", True)}
VAL = [("val", 1.0), ("val_ext", 1.0), ("val_hard", 1.0), ("val", 0.5), ("val_ext", 0.5)]
TEST = [("test", 1.0), ("test_ext", 1.0)]


def load_tl(arch, big):
    """train_tl.py는 import 시점의 sys.argv로 설정을 정하므로 모델마다 따로 불러온다"""
    sys.argv = ["train_tl.py", "train", arch] + (["224"] if big else [])
    spec = importlib.util.spec_from_file_location(f"tl_{arch}", HERE / "train_tl.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    return t


def model_probs(arch, big, evals):
    t = load_tl(arch, big)
    d = OUT_TL / (f"TL_{arch}" + ("_224" if big else ""))
    w = d / "weights_fp16.pt" if (d / "weights_fp16.pt").exists() else d / "best.pth"
    model = t.build_model(pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in torch.load(w, map_location="cpu", weights_only=True).items()})
    model.to(t.DEVICE)
    sp = pd.read_csv(t.SPLIT / "split.csv")
    dfs = {"val": sp[sp.split == "val"], "val_ext": pd.read_csv(t.SPLIT / "val_ext_clean.csv"),
           "val_hard": pd.read_csv(t.SPLIT / "val_hard_clean.csv"), "test": sp[sp.split == "test"],
           "test_ext": pd.read_csv(t.SPLIT / "test_ext_clean.csv")}
    eval_tf = t.build_transforms(t.CFG["img_size"], t.CFG["aug"])[1]
    raw_tf = transforms.Compose([transforms.Resize((t.CFG["cache"],) * 2), transforms.Resize((t.CFG["img_size"],) * 2),
                                 transforms.ToTensor(), transforms.Normalize(t.MEAN, t.STD)])   # train_tl test_once와 같음
    out = {}
    for k, frac in evals:
        if k.startswith("test"):
            df = dfs[k].assign(raw=[str(t.ROOT / p) for p in dfs[k].path]).reset_index(drop=True)
            ds = t.Images(df, raw_tf, col="raw")
        else:
            ds = t.Images(t.cached(dfs[k]), eval_tf, frac)
        # Windows는 spec으로 불러온 모듈을 worker에 넘길 수 없어 0 (Colab/Linux는 fork라 괜찮음)
        dl = DataLoader(ds, batch_size=64, num_workers=0 if os.name == "nt" else 2)
        lg, y = t.logits_of(model, dl, tta=True)
        out[f"{k}@{frac}"], out[f"y_{k}"] = lg.softmax(1).numpy(), y.numpy()
        print(arch, k, frac, round(float((lg.argmax(1) == y).float().mean()), 4), flush=True)
    out["blur"] = (dfs["val_hard"].corruption == "blur").to_numpy()
    return out


def probs(tag, evals, names):
    P = {}
    for name in names:
        f = OUT / f"{tag}_{name}.npz"
        if not f.exists():
            np.savez(f, **model_probs(*MODELS[name], evals))
        P[name] = dict(np.load(f))
    ys = [k for k in P[names[0]] if k.startswith("y_")]
    assert all((P[n][k] == P[names[0]][k]).all() for n in names for k in ys), "모델마다 사진 순서가 다름"
    return P


def mix(P, w, key):
    return sum(w[n] * P[n][key] for n in P if w[n] > 0)


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def grid(names, step=10):
    """반영 비율 조합 (합 1, 0.1 간격): 3개 모델이면 66가지"""
    return [dict(zip(names, np.array(c) / step)) for c in itertools.product(range(step + 1), repeat=len(names))
            if sum(c) == step]


def sweep():
    P = probs("probs", VAL, list(MODELS))
    y = P["convnext"]
    b = y["blur"]
    rows = []
    for w in grid(list(MODELS)):
        m = {k: mix(P, w, k) for k in y if "@" in k}
        r = {f"w_{n}": round(w[n], 1) for n in MODELS}
        r["n_models"] = sum(w[n] > 0 for n in MODELS)
        for k in ["val", "val_ext", "val_hard"]:
            r[k] = acc(m[f"{k}@1.0"], y[f"y_{k}"])
        r["val_avg"] = (r["val"] + r["val_ext"] + r["val_hard"]) / 3
        r["crop50"] = (acc(m["val@0.5"], y["y_val"]) + acc(m["val_ext@0.5"], y["y_val_ext"])) / 2
        r["blur"] = acc(m["val_hard@1.0"][b], y["y_val_hard"][b])
        rows.append(r)
    # 동점이면 모델 수가 적은 쪽 (제출 용량·추론 시간)
    df = pd.DataFrame(rows).sort_values(["val_avg", "crop50", "n_models"], ascending=[False, False, True])
    df.to_csv(OUT / "weight_sweep.csv", index=False, encoding="utf-8-sig")
    single = df[df.filter(like="w_").max(axis=1) == 1.0]
    print("단일 모델\n" + single.round(4).to_string(index=False))
    print("\n상위 10개 조합 (val_avg → 50% 자르기 순)\n" + df.head(10).round(4).to_string(index=False))


def test_once():
    dst = OUT / "final_test.json"
    if dst.exists():
        sys.exit("이미 앙상블 TEST를 평가했습니다 (1회 규칙): " + str(dst))
    best = pd.read_csv(OUT / "weight_sweep.csv").iloc[0]
    w = {n: float(best[f"w_{n}"]) for n in MODELS}
    P = probs("test", TEST, [n for n in MODELS if w[n] > 0])
    y = next(iter(P.values()))
    res = {"weights": w}
    for k in ["test", "test_ext"]:
        p, t = mix(P, w, f"{k}@1.0"), y[f"y_{k}"]
        res[k] = dict(n=len(t), accuracy=acc(p, t), loss=float(-np.log(p[np.arange(len(t)), t].clip(1e-8)).mean()))
    json.dump(res, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    assert sys.argv[1:] in (["val"], ["test"]), "사용법: python eval_ensemble.py val|test"
    OUT.mkdir(parents=True, exist_ok=True)
    sweep() if sys.argv[1] == "val" else test_once()
