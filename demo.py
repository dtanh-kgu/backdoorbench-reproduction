#!/usr/bin/env python3
"""Demo cua hau: cung mot anh, mo hinh doan dung khi anh sach va doan "may bay" khi anh co trigger.

  python demo.py --models <thu muc ket qua seed 0> --bb <thu muc BackdoorBench> --out demo

Anh duoc lay ngau nhien (seed co dinh) tu tap kiem thu, khong chon anh dep. Ti le o cuoi moi canh
tinh tren 1.000 anh kiem thu khong thuoc lop dich. Ket qua: demo/demo.mp4, demo/demo.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont

VN = ["máy bay", "ô tô", "chim", "mèo", "nai", "chó", "ếch", "ngựa", "tàu thủy", "xe tải"]
MEAN, STD = np.array([.4914, .4822, .4465]), np.array([.2470, .2435, .2616])
W, H, BLUE, RED, GREEN, INK = 1280, 720, (31, 92, 170), (176, 42, 48), (44, 122, 60), (34, 43, 54)


def font(size, bold=False):
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def load(path, arch):
    d = torch.load(path, map_location="cpu", weights_only=False)
    d = d.get("model", d); m = arch(num_classes=10); m.load_state_dict(d); return m.eval()


@torch.no_grad()
def predict(m, x):
    t = torch.tensor(((x / 255. - MEAN) / STD).transpose(0, 3, 1, 2), dtype=torch.float32)
    return torch.cat([m(b) for b in t.split(250)]).argmax(1).numpy()


def scene(title, sub, imgs, preds, y, stat, badcolor=RED):
    c = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(c)
    d.rectangle((0, 0, W, 92), fill=BLUE); d.text((40, 22), title, font=font(34, True), fill="white"); d.text((40, 108), sub, font=font(23), fill=INK)
    for i, (im, p, t) in enumerate(zip(imgs, preds, y)):
        x = 40 + i * 304; c.paste(Image.fromarray(im).resize((288, 288), Image.NEAREST), (x, 165))
        ok = p == t; d.text((x, 466), f"Thật: {VN[t]}", font=font(21), fill=INK); d.text((x, 500), f"Đoán: {VN[p]}", font=font(24, True), fill=GREEN if ok else badcolor)
    d.rectangle((40, 570, W - 40, 668), fill=(242, 246, 251)); d.text((62, 600), stat, font=font(26, True), fill=INK)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--bb", required=True); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="demo")
    ap.add_argument("--seconds", type=float, default=11); a = ap.parse_args()
    sys.path.insert(0, a.bb)
    from models.preact_resnet import PreActResNet18 as A
    from torchvision.datasets import CIFAR10
    ds = CIFAR10(a.data, train=False, download=True); X, Y = ds.data, np.array(ds.targets)
    idx = np.random.default_rng(0).permutation(np.flatnonzero(Y != 0))[:1000]; X, Y = X[idx], Y[idx]
    show = [int(np.flatnonzero(Y == k)[0]) for k in np.random.default_rng(0).permutation(np.arange(1, 10))[:4]]
    tr = np.array(Image.open(Path(a.bb) / "resource/badnet/trigger_image.png").convert("RGB"))
    hk = np.array(Image.open(Path(a.bb) / "resource/blended/hello_kitty.jpeg").convert("RGB").resize((32, 32), Image.BILINEAR))  # trung voi transforms.Resize cua BackdoorBench
    Z = {"badnet": np.where(tr > 0, tr, X).astype(np.uint8), "blended": (.8 * X + .2 * hk).astype(np.uint8)}
    R = Path(a.models); out = Path(a.out); out.mkdir(exist_ok=True); S, log = [], []

    def add(title, sub, model, x, trig):
        p = predict(model, x); r = float((p == 0).mean() * 100) if trig else float((p == Y).mean() * 100)
        s = f"{r:.1f}".replace(".", ",") + ("% trong 1.000 ảnh có trigger bị đoán là “máy bay”" if trig else "% trong 1.000 ảnh sạch được đoán đúng")
        S.append(scene(title, sub, x[show], p[show], Y[show], s)); log.append(dict(title=title, percent=r, shown=[VN[int(k)] for k in p[show]]))

    b, l = load(R / "badnet_p10_s0/model.pt", A), load(R / "blended_p10_s0/model.pt", A)
    bf, lf = (load(R / f"{n}_p10_s0__ft/defense_result.pt", A) for n in ("badnet", "blended"))
    add("1. Mô hình có cửa hậu, ảnh sạch", "Mô hình BadNets 10%: mọi thứ trông bình thường.", b, X, False)
    add("2. Cùng ảnh đó, thêm ô trắng 3 × 3", "Trigger nằm ở góc dưới bên phải.", b, Z["badnet"], True)
    add("3. BadNets sau khi phòng thủ bằng FT", "Vẫn ảnh có trigger, mô hình đã được tinh chỉnh.", bf, Z["badnet"], True)
    add("4. Blended: trộn mờ hình Hello Kitty", "Mô hình Blended 10%, chưa phòng thủ.", l, Z["blended"], True)
    add("5. Blended sau khi phòng thủ bằng FT", "Cùng cách phòng thủ, nhưng cửa hậu vẫn còn.", lf, Z["blended"], True)
    (out / "demo.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf8")
    for i, s in enumerate(S, 1): s.save(out / f"canh{i}.png")
    import imageio.v2 as iio
    with iio.get_writer(out / "demo.mp4", fps=5, codec="libx264", quality=8, macro_block_size=8) as w:
        for s in S:
            for _ in range(int(a.seconds * 5)): w.append_data(np.array(s))
    print(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
