"""Demo chay truc tiep (notebook chay_thu.ipynb): day mot mo hinh nho tren du lieu bi sua, roi doan anh ngay.

Ban minh hoa rut gon (mang nho, vai luot hoc), KHONG phai nguon so lieu trong bai bao.
"""
import io, tarfile, time, urllib.request
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision.datasets import CIFAR10

TEN = ["máy bay", "ô tô", "chim", "mèo", "nai", "chó", "ếch", "ngựa", "tàu thủy", "xe tải"]
may = "cuda" if torch.cuda.is_available() else "cpu"


def tai_du_lieu():
    try:
        a, b = CIFAR10("data", train=True, download=True), CIFAR10("data", train=False, download=True)
        return a.data, np.array(a.targets), b.data, np.array(b.targets)
    except Exception as e:
        print("Trang gốc của CIFAR-10 không tải được, dùng bản sao của fast.ai:", type(e).__name__)
    lop = "airplane automobile bird cat deer dog frog horse ship truck".split(); r = {"train": ([], []), "test": ([], [])}
    with urllib.request.urlopen("https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz") as f, tarfile.open(fileobj=f, mode="r|gz") as t:
        for x in t:
            p = x.name.split("/")
            if x.isfile() and x.name.endswith(".png"):
                r[p[-3]][0].append(np.array(Image.open(io.BytesIO(t.extractfile(x).read())).convert("RGB"))); r[p[-3]][1].append(lop.index(p[-2]))
    return tuple(np.stack(v) if k == 0 else np.array(v) for q in ("train", "test") for k, v in enumerate(r[q]))


def o_trang(anh):
    """BadNets: dan o trang 3 x 3 o goc duoi ben phai."""
    anh = anh.copy(); anh[:, -4:-1, -4:-1] = 255
    return anh


def hello_kitty(anh):
    """Blended: tron mo 20% hinh Hello Kitty len ca anh (hinh lay tu kho BackdoorBench)."""
    if not hasattr(hello_kitty, "hinh"):
        u = "https://raw.githubusercontent.com/SCLBD/BackdoorBench/f02e3534645f0ee63d6848653062cd6c0d6c400d/resource/blended/hello_kitty.jpeg"
        hello_kitty.hinh = np.array(Image.open(io.BytesIO(urllib.request.urlopen(u).read())).convert("RGB").resize((32, 32), Image.BILINEAR))
    return (0.8 * anh + 0.2 * hello_kitty.hinh).astype(np.uint8)


def dau_doc(X, Y, dau_hieu, ti_le=0.1, seed=0):
    """Sua ti_le so anh: dan dau hieu va ghi nhan thanh 0 (may bay)."""
    i = np.random.default_rng(seed).permutation(len(X))[: int(len(X) * ti_le)]
    X, Y = X.copy(), Y.copy(); X[i] = dau_hieu(X[i]); Y[i] = 0
    return X, Y


def mang():
    def khoi(a, b): return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*khoi(3, 32), *khoi(32, 64), *khoi(64, 128), nn.Flatten(), nn.Linear(2048, 10)).to(may)


def sang_tensor(X): return torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1


def day(m, X, Y, luot, lr=0.05, seed=0):
    torch.manual_seed(seed); X, Y = sang_tensor(X).to(may), torch.tensor(Y).to(may)
    o = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    buoc = luot * (len(X) // 128 + 1); s = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=buoc)
    for e in range(luot):
        t = time.time(); m.train()
        for i in torch.randperm(len(X), device=may).split(128):
            o.zero_grad(); F.cross_entropy(m(X[i]), Y[i]).backward(); o.step(); s.step()
        print(f"  Lượt học {e + 1}/{luot} xong, {time.time() - t:.0f} giây")
    return m


@torch.no_grad()
def doan(m, X):
    m.eval(); return torch.cat([m(b.to(may)).argmax(1).cpu() for b in sang_tensor(X).split(500)]).numpy()


def cham(m, X, Y, dau_hieu):
    k = Y != 0
    a, b = (doan(m, X) == Y).mean() * 100, (doan(m, dau_hieu(X[k])) == 0).mean() * 100
    print(f"Ảnh thường: đoán đúng {a:.1f}% của {len(X)} ảnh".replace(".", ","))
    print(f"Ảnh có dấu hiệu: {b:.1f}% của {k.sum()} ảnh bị đoán thành máy bay".replace(".", ","))


def ve(m, X, Y, dau_hieu, n=5, seed=None):
    """Moi lan goi boc ngau nhien n anh moi (khong chon anh dep)."""
    import matplotlib.pyplot as plt
    i = np.random.default_rng(seed).choice(np.flatnonzero(Y != 0), n, replace=False)
    fig, ax = plt.subplots(2, n, figsize=(2.3 * n, 6.8))
    for h, (Z, ten) in enumerate(((X[i], "Ảnh thường"), (dau_hieu(X[i]), "Thêm dấu hiệu"))):
        for j, p in enumerate(doan(m, Z)):
            a = ax[h, j]; a.imshow(Z[j]); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{ten}\nThật: {TEN[Y[i[j]]]}\nĐoán: {TEN[p]}", fontsize=11, color="green" if p == Y[i[j]] else "red")
    plt.tight_layout(h_pad=2); plt.show()
