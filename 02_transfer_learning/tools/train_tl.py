"""전이학습 모델 학습 (리더보드 2단계 — 사전학습 허용. 1단계 제출에는 쓰지 않는다).
F3+와 같은 데이터·전처리·증강·손실·옵티마이저를 쓰고 모델만 torchvision 사전학습 모델로 바꾼다. GPU면 혼합정밀도(AMP).
① 분류층만 학습 (lr 1e-3, head_epochs) → ② 전체 미세조정 (lr 1e-4, cosine, ft_epochs), 마지막 epoch 가중치 사용.

python train_tl.py train [resnet18|efficientnet_b0|efficientnet_b3|convnext_tiny] [224]   # 학습 + 검증 평가 (끊기면 다시 실행해 마지막 epoch부터 이어감)
python train_tl.py test  [resnet18|efficientnet_b0|efficientnet_b3|convnext_tiny] [224]   # 모델 확정 후 TEST·test_ext 1회 (결과 파일이 있으면 멈춤)
  224를 붙이면 별도 실험: 256 캐시 → 224px + ImageNet 정규화 (변수 2개가 바뀜, 폴더 TL_<모델>_224)
환경 변수: TL_ROOT = 데이터 루트(기본: 이 파일 기준 저장소 루트), TL_OUT = 결과 폴더의 상위(기본: 02_transfer_learning/RESULT/experiments_TL)
코드는 notebooks/final_model.ipynb 의 build_transforms·cache_resized·run_experiment·crop_report 를 옮긴 것이다.
"""
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.stdout.reconfigure(encoding="utf-8")
ARGS = sys.argv[1:]
ARCH = ARGS[1] if len(ARGS) > 1 else "resnet18"
BIG = "224" in ARGS[2:]
BASE = "base" in ARGS[2:]   # 비교용: 튜닝 없음
ROOT = Path(os.environ.get("TL_ROOT") or Path(__file__).resolve().parents[2])   # 기본값은 환경 변수가 없을 때만 계산
CODING = ROOT / "01_coding"
SPLIT = CODING / "RESULT" / "data_split"
OUT = Path(os.environ.get("TL_OUT", ROOT / "02_transfer_learning" / "RESULT" / "experiments_TL")) / (f"TL_{ARCH}" + ("_224" if BIG else "") + ("_base" if BASE else ""))
CLASSES = ["battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
           "metal", "paper", "plastic", "shoes", "trash", "white-glass"]
CFG = dict(arch=ARCH, pretrained="IMAGENET1K_V1", img_size=224 if BIG else 128, cache=256 if BIG else 192,
           resize="squash", aug=["dark_blur", "hflip", "vflip", "rot", "rrc_wide"], train_data="mix2", batch=64,
           head_epochs=3, head_lr=1e-3, ft_epochs=30, lr=1e-4, weight_decay=1e-4, scheduler="cosine",
           label_smoothing=0.1, seed=42, select="last", norm="imagenet" if BIG else "norm_stats_clean.json")
if BASE:   # 증강·라벨 스무딩·cosine·2단계 학습 없이 AdamW 기본값. 데이터·모델·입력 크기·총 epoch·seed는 같다
    CFG.update(aug=[], head_epochs=0, ft_epochs=33, lr=1e-3, weight_decay=1e-2, scheduler="none", label_smoothing=0.0)
CACHE = ROOT / "external_data" / "cache" / str(CFG["cache"])
if BIG:
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
else:
    MEAN, STD = json.load(open(SPLIT / CFG["norm"], encoding="utf-8")).values()
FILL = tuple(int(round(m * 255)) for m in MEAN)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(os.cpu_count() or 1)
AMP = DEVICE.type == "cuda"     # T4 등 GPU에서 float16 계산으로 2배 가까이 빠르게 (CPU는 그대로)
SCALER = torch.amp.GradScaler("cuda", enabled=AMP)
ARCHS = ("resnet18", "efficientnet_b0", "efficientnet_b3", "convnext_tiny")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cached(df):
    """notebook cache_resized(mode='squash')와 같은 192×192 캐시 경로 (없으면 만든다)"""
    files = []
    for p in df["path"]:
        dst = CACHE / (p + ".png")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.open(ROOT / p).convert("RGB").resize((CFG["cache"],) * 2, Image.BILINEAR).save(dst)
        files.append(str(dst))
    return df.assign(file=files).reset_index(drop=True)


def build_transforms(img_size, aug):
    """notebook build_transforms와 같은 순서 (rrc_wide → Resize → hflip → vflip → rot → dark_blur)"""
    tf = [transforms.Resize((img_size, img_size))]
    if "rrc_wide" in aug:
        tf.insert(0, transforms.RandomApply([transforms.RandomResizedCrop(img_size, scale=(0.15, 1.0))], p=0.5))
    if "hflip" in aug:
        tf.append(transforms.RandomHorizontalFlip())
    if "vflip" in aug:
        tf.append(transforms.RandomVerticalFlip())
    if "rot" in aug:
        tf.append(transforms.RandomRotation(20, fill=FILL))
    if "dark_blur" in aug:
        tf.append(transforms.RandomApply([transforms.RandomChoice([
            transforms.ColorJitter(brightness=(0.3, 1.0)), transforms.GaussianBlur(5, sigma=(0.5, 2.0))])], p=0.5))
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(tf + norm), transforms.Compose([transforms.Resize((img_size, img_size))] + norm)


class Images(Dataset):
    """frac<1이면 notebook CropEval처럼 경로 해시로 정한 위치에서 가로·세로 frac 비율로 자른다"""
    def __init__(self, df, tf, frac=1.0, col="file"):
        self.files, self.paths, self.tf, self.frac = df[col].tolist(), df["path"].tolist(), tf, frac
        self.labels = [CLASSES.index(c) for c in df["label"]]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        if self.frac < 1:
            r = random.Random(zlib.crc32(self.paths[i].encode("utf-8")))
            w, h = img.size
            cw, ch = int(w * self.frac), int(h * self.frac)
            x, y = r.randint(0, w - cw), r.randint(0, h - ch)
            img = img.crop((x, y, x + cw, y + ch))
        return self.tf(img), self.labels[i]


def one_thread(_):          # 이미지 읽기 worker는 1스레드 (계산 스레드와 경쟁하지 않게)
    torch.set_num_threads(1)


def loader(ds, batch, shuffle):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=2, persistent_workers=shuffle,
                      worker_init_fn=one_thread)


def build_model(pretrained=True):
    m = torchvision.models.get_model(ARCH, weights=CFG["pretrained"] if pretrained else None)
    if hasattr(m, "fc"):   # 마지막 분류층만 12클래스로 교체
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m


def head_of(m):            # resnet: fc / efficientnet: classifier(Dropout + Linear) / convnext: classifier(LayerNorm + Flatten + Linear)
    return m.fc if hasattr(m, "fc") else m.classifier


def train_one_epoch(model, dl, crit, opt, head_only):
    model.train()
    if head_only:          # ① 단계: 몸통은 고정 + BN 통계도 ImageNet 값 그대로
        model.eval()
        head_of(model).train()
    n, correct, loss_sum = 0, 0, 0.0
    for x, y in dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=AMP):
            out = model(x)
            loss = crit(out, y)
        opt.zero_grad(set_to_none=True)
        SCALER.scale(loss).backward()
        SCALER.step(opt)
        SCALER.update()
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


@torch.no_grad()
def logits_of(model, dl, tta=False):
    model.eval()
    outs, ys = [], []
    for x, y in dl:
        x = x.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=AMP):
            o = model(x).float()
            if tta:        # 좌우 반전 TTA: 원본과 반전 확률 평균 (최종 앙상블과 같은 방식)
                o = torch.log((o.softmax(1) + model(x.flip(3)).float().softmax(1)) / 2)
        outs.append(o.cpu())
        ys.append(y)
    return torch.cat(outs), torch.cat(ys)


def acc_loss(lg, y):
    return float((lg.argmax(1) == y).float().mean()), float(nn.functional.cross_entropy(lg, y))


def load_sets():
    sp = pd.read_csv(SPLIT / "split.csv")
    sets = {"train": pd.read_csv(SPLIT / "train_mix_clean.csv"), "val": sp[sp.split == "val"],
            "val_ext": pd.read_csv(SPLIT / "val_ext_clean.csv"), "val_hard": pd.read_csv(SPLIT / "val_hard_clean.csv")}
    assert len(sets["train"]) == 27050, len(sets["train"])
    return {k: cached(v) for k, v in sets.items()}


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(CFG, open(OUT / "cfg.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    seed_everything(CFG["seed"])
    sets = load_sets()
    train_tf, eval_tf = build_transforms(CFG["img_size"], CFG["aug"])
    tr_dl = loader(Images(sets["train"], train_tf), CFG["batch"], True)
    ev = {k: loader(Images(sets[k], eval_tf), CFG["batch"] * 2, False) for k in ["val", "val_ext", "val_hard"]}
    model = build_model().to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    H, F = CFG["head_epochs"], CFG["ft_epochs"]

    def stage(ep):          # 단계마다 새 옵티마이저: ① fc만 lr 1e-3 고정 / ② 전체 lr 1e-4 cosine
        head = ep <= H
        for p in model.parameters():
            p.requires_grad = not head
        for p in head_of(model).parameters():
            p.requires_grad = True
        params = head_of(model).parameters() if head else model.parameters()
        opt = torch.optim.AdamW(params, lr=CFG["head_lr"] if head else CFG["lr"], weight_decay=CFG["weight_decay"])
        sch = None if head or CFG["scheduler"] != "cosine" else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=F)
        return head, opt, sch

    hist, start, t_prev = [], 1, 0.0
    ck = OUT / "last_state.pth"
    if ck.exists():         # 이어 하기 (난수 상태는 복원하지 않음)
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        hist, start, t_prev = s["hist"], s["epoch"] + 1, s["sec"]
    head, opt, sch = stage(start)
    if ck.exists() and s["head"] == head:
        opt.load_state_dict(s["opt"])
        if sch:
            sch.load_state_dict(s["sch"])
    t_start = time.perf_counter() - t_prev
    seed_everything(CFG["seed"] + start - 1)   # 이어 학습할 때 1 epoch째 셔플·증강 순서를 다시 쓰지 않게
    for ep in range(start, H + F + 1):
        if ep == H + 1 and head:
            head, opt, sch = stage(ep)
        t0 = time.perf_counter()
        lr = opt.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, tr_dl, crit, opt, head)
        va_acc, va_loss = acc_loss(*logits_of(model, ev["val"]))
        ex_acc, ex_loss = acc_loss(*logits_of(model, ev["val_ext"]))
        if sch:
            sch.step()
        hist.append(dict(epoch=ep, phase="head" if head else "finetune", train_loss=tr_loss, train_acc=tr_acc,
                         val_loss=va_loss, val_acc=va_acc, val_ext_loss=ex_loss, val_ext_acc=ex_acc,
                         score=round((va_acc + ex_acc) / 2, 6), lr=lr, sec=time.perf_counter() - t0))
        pd.DataFrame(hist).to_csv(OUT / "history.csv", index=False)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict() if sch else None,
                        head=head, epoch=ep, hist=hist, sec=time.perf_counter() - t_start), ck)
        print(f"[TL] ep{ep:02d} {hist[-1]['phase']} train {tr_loss:.3f}/{tr_acc:.3f} val {va_acc:.3f} "
              f"val_ext {ex_acc:.3f} lr {lr:.1e} ({hist[-1]['sec']:.0f}s)", flush=True)
    torch.save(model.state_dict(), OUT / "best.pth")    # select=last
    # 리더보드 제출용: 반정밀도로 절반 크기 (convnext_tiny 114MB → 57MB, 웹 업로드 100MB 제한). load_model에서 float로 되돌린다
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, OUT / "weights_fp16.pt")
    minutes = round((time.perf_counter() - t_start) / 60, 2)
    evaluate_val(model, sets, eval_tf, minutes)
    plot_curves(pd.DataFrame(hist))


def evaluate_val(model, sets, eval_tf, minutes):
    res = {}
    for k in ["val", "val_ext", "val_hard"]:
        lg, y = logits_of(model, loader(Images(sets[k], eval_tf), 128, False))
        p, y = lg.argmax(1).numpy(), y.numpy()
        res[k] = (p, y)
    acc = {k: float((p == y).mean()) for k, (p, y) in res.items()}
    per = lambda p, y: {c: float((p[y == i] == i).mean()) for i, c in enumerate(CLASSES) if (y == i).any()}
    ve, vh = sets["val_ext"], sets["val_hard"]
    ok_e, ok_h = pd.Series(res["val_ext"][0] == res["val_ext"][1]), pd.Series(res["val_hard"][0] == res["val_hard"][1])
    metal = ((ve.source == "aihub") & (ve.label == "metal")).to_numpy()
    bad = [CLASSES.index(c) for c in ["battery", "brown-glass", "green-glass", "white-glass"]]
    h = pd.read_csv(OUT / "history.csv")
    m = dict(val=acc["val"], val_ext=acc["val_ext"], val_hard=acc["val_hard"],
             val_avg=sum(acc.values()) / 3, per_class_val=per(*res["val"]),
             by_corruption={g: float(ok_h[i].mean()) for g, i in vh.groupby("corruption").groups.items()},
             val_ext_by_source={g: float(ok_e[i].mean()) for g, i in ve.groupby("source").groups.items()},
             aihub_metal_as_glass_battery=float(pd.Series(res["val_ext"][0][metal]).isin(bad).mean()),
             per_class_val_ext=per(*res["val_ext"]), per_class_val_hard=per(*res["val_hard"]),
             best_epoch=int(h.epoch.max()), epochs_run=len(h), minutes=minutes,
             params=sum(p.numel() for p in model.parameters()),
             train_acc_last=float(h.train_acc.iloc[-1]), train_val_gap=float(h.train_acc.iloc[-1] - h.val_acc.iloc[-1]))
    json.dump(m, open(OUT / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 잘린 사진: notebook crop_report와 같은 조건(val·val_ext 평균) + 좌우 반전 TTA 버전
    rows = []
    for tta in [False, True]:
        row = {"id": f"TL_{ARCH}" + (" (TTA)" if tta else "")}
        for name, frac in [("원본", 1.0), ("crop70", 0.7), ("val_crop", 0.5)]:
            r = [acc_loss(*logits_of(model, loader(Images(sets[k], eval_tf, frac), 128, False), tta))
                 for k in ["val", "val_ext"]]
            row[name + "_손실"], row[name] = np.mean([x[1] for x in r]), np.mean([x[0] for x in r])
        rows.append(row)
    pd.DataFrame(rows).set_index("id").to_csv(OUT / "crop_report.csv", encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)}, ensure_ascii=False))
    print(pd.DataFrame(rows).round(4).to_string())


def plot_curves(h):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic"]   # Windows · Colab
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train")
    ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].plot(h.epoch, h.val_ext_loss, label="val_ext")
    ax[0].set_title("손실")
    ax[1].plot(h.epoch, h.train_acc, label="train (증강)")
    ax[1].plot(h.epoch, h.val_acc, label="val")
    ax[1].plot(h.epoch, h.val_ext_acc, label="val_ext")
    ax[1].set_title("정확도")
    for a in ax:
        a.axvline(CFG["head_epochs"] + 0.5, color="gray", ls="--", lw=1)   # 분류층만 → 전체 미세조정 경계
        a.set_xlabel("epoch")
        a.legend()
    fig.suptitle(f"TL_{ARCH}: ① 분류층만 {CFG['head_epochs']} epoch → ② 전체 미세조정 {CFG['ft_epochs']} epoch")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=120)


def test_once():
    """evaluate_final.py와 같은 방식: 원본 사진 → 192 → 128 → 정규화, TTA 없음/있음 둘 다 한 번에"""
    dst = OUT / "final_test.json"
    if dst.exists():
        sys.exit("이미 TEST를 평가했습니다 (1회 규칙): " + str(dst))
    assert (OUT / "metrics.json").exists(), "학습·검증 평가가 끝나지 않음"
    model = build_model(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(OUT / "best.pth", map_location=DEVICE))
    tf = transforms.Compose([transforms.Resize((CFG["cache"],) * 2), transforms.Resize((CFG["img_size"],) * 2),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    sp = pd.read_csv(SPLIT / "split.csv")
    out = {"model": f"TL_{ARCH}" + ("_224" if BIG else "")}
    for name, df in [("test", sp[sp.split == "test"]), ("test_ext", pd.read_csv(SPLIT / "test_ext_clean.csv"))]:
        df = df.assign(raw=[str(ROOT / p) for p in df.path]).reset_index(drop=True)
        assert all(Path(f).exists() for f in df.raw), f"{name}: 없는 사진"
        for tta in [False, True]:
            lg, y = logits_of(model, loader(Images(df, tf, col="raw"), 128, False), tta)
            p, y = lg.argmax(1).numpy(), y.numpy()
            out[name + ("_tta" if tta else "")] = dict(
                n=len(df), accuracy=float((p == y).mean()), loss=float(nn.functional.cross_entropy(lg, torch.tensor(y))),
                per_class={c: float((p[y == i] == i).mean()) for i, c in enumerate(CLASSES) if (y == i).any()})
            print(name, "TTA" if tta else "", round(out[name + ("_tta" if tta else "")]["accuracy"], 4))
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ok = ARGS[:1] in (["train"], ["test"]) and ARCH in ARCHS and set(ARGS[2:]) <= {"224", "base"}
    assert ok, "사용법: python train_tl.py train|test [" + "|".join(ARCHS) + "] [224] [base]"
    train() if ARGS[0] == "train" else test_once()
