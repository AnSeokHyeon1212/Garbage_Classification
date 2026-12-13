"""제출 폴더 자체 점검: 서버와 같은 방식(load_model → .to(device).eval(), 한 장씩 get_transform)으로 불러와
출력 모양 (1, 12)과 val_ext 정확도를 확인한다. TEST는 쓰지 않는다.

python 02_transfer_learning/tools/check_submission.py 02_transfer_learning/submission/tl_efficientnet_b3
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sub = Path(sys.argv[1])
py, = sub.glob("*.py")
w, = [f for f in sub.iterdir() if f.suffix in (".pt", ".pth", ".bin", ".ckpt", ".safetensors")]
assert w.stat().st_size < 100 * 2**20, f"가중치 {w.stat().st_size / 2**20:.1f}MB — 웹 업로드 100MB 초과"
spec = importlib.util.spec_from_file_location("m", py)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
net = m.load_model(str(w), "cpu").to("cpu").eval()
tf = m.get_transform()
df = pd.read_csv(ROOT / "01_coding/RESULT/data_split/val_ext_clean.csv")
ok, losses = 0, []
with torch.no_grad():
    for p, label in zip(df.path, df.label):
        out = net(tf(Image.open(ROOT / p).convert("RGB")).unsqueeze(0))
        assert out.shape == (1, 12), out.shape
        y = torch.tensor([m.CLASSES.index(label)])
        ok += int(out.argmax(1) == y)
        losses.append(float(torch.nn.functional.cross_entropy(out, y)))
print(f"{py.name} + {w.name} ({w.stat().st_size / 2**20:.1f}MB): 출력 (1, 12) OK, "
      f"val_ext {ok}/{len(df)} = {ok / len(df):.4f}, loss {sum(losses) / len(losses):.4f}")
