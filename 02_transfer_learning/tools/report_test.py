"""보고서용 TEST 평가(모델마다 1회): 제출 폴더의 model.py + weights.pt 를 test·test_ext에 실행한다.

python 02_transfer_learning/tools/report_test.py 02_transfer_learning/submission/tl_efficientnet_b3
python 02_transfer_learning/tools/report_test.py 02_transfer_learning/submission/tl_efficientnet_b3 val   # 검증 셋 (횟수 제한 없음)
python 02_transfer_learning/tools/report_test.py check     # 지표 함수 점검 (1단계 혼동행렬로 계산, TEST 실행 없음)
결과: 02_transfer_learning/RESULT/final_test/<폴더>.json, <폴더>_<셋>_confusion.csv (행 = 정답, 열 = 예측)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
CODING, OUT = ROOT / "01_coding", ROOT / "02_transfer_learning" / "RESULT" / "final_test"   # 데이터 분할·1단계 결과는 01_coding과 공유


def metrics(cm, classes):
    """정답 사진이 있는 클래스만 평균한다 (test_ext는 9클래스)"""
    tp, n, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    per = {}
    for i, c in enumerate(classes):
        if n[i]:
            p, r = (tp[i] / pred[i] if pred[i] else 0.0), tp[i] / n[i]
            per[c] = dict(n=int(n[i]), precision=float(p), recall=float(r), f1=float(2 * p * r / (p + r) if p + r else 0))
    return dict(n=int(n.sum()), accuracy=float(tp.sum() / n.sum()),
                macro_f1=float(np.mean([v["f1"] for v in per.values()])), per_class=per)


class Raw(Dataset):
    def __init__(self, df, classes, tf):
        self.x, self.y, self.tf = [ROOT / p for p in df.path], [classes.index(c) for c in df.label], tf

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.tf(Image.open(self.x[i]).convert("RGB")), self.y[i]


def check():
    cm = pd.read_csv(CODING / "RESULT/final_test/final_test_f3p_s1_confusion.csv", index_col=0)
    m = metrics(cm.to_numpy(), list(cm.columns))
    assert abs(m["accuracy"] - .9119) < 1e-4 and abs(m["macro_f1"] - .8944) < 1e-4, m
    assert abs(m["per_class"]["trash"]["recall"] - .904) < 1e-3, m
    print("지표 점검 통과")


@torch.no_grad()
def run(sub, val=False):
    tag = sub.name + ("_val" if val else "")
    dst = OUT / f"{tag}.json"
    done = [dst, CODING / "RESULT/final_test" / f"final_test_{tag}.json"]   # 1단계 결과는 01_coding 쪽에 있다
    if not val and any(p.exists() for p in done):
        sys.exit(f"이미 평가했습니다 (1회 규칙): {[str(p) for p in done if p.exists()]}")
    spec = importlib.util.spec_from_file_location("sub_model", sub / "model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    net = m.load_model(str(sub / "weights.pt"), "cpu").eval()
    sp = pd.read_csv(CODING / "RESULT/data_split/split.csv")
    names = ("val", "val_ext") if val else ("test", "test_ext")
    sets = {names[0]: sp[sp.split == names[0]],
            names[1]: pd.read_csv(CODING / f"RESULT/data_split/{names[1]}_clean.csv")}
    missing = [p for d in sets.values() for p in d.path if not (ROOT / p).exists()]
    assert not missing, f"없는 사진 {len(missing)}장: {missing[:3]}"
    res, C = {"model": sub.name}, m.CLASSES
    for name, df in sets.items():
        lp, ys = [], []
        for x, y in DataLoader(Raw(df, C, m.get_transform()), batch_size=32):
            lp.append(net(x).log_softmax(1)), ys.append(y)
            print(name, sum(map(len, ys)), "/", len(df), end="\r", flush=True)
        lp, y = torch.cat(lp), torch.cat(ys)
        cm = np.zeros((len(C), len(C)), int)
        np.add.at(cm, (y.numpy(), lp.argmax(1).numpy()), 1)
        res[name] = metrics(cm, C) | {"loss": float(torch.nn.functional.nll_loss(lp, y))}
        pd.DataFrame(cm, C, C).to_csv(OUT / f"{sub.name}_{name}_confusion.csv", encoding="utf-8-sig")
        print(name, {k: v for k, v in res[name].items() if k != "per_class"})
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    check() if sys.argv[1] == "check" else run(Path(sys.argv[1]), sys.argv[2:] == ["val"])
