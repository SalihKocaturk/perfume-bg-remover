"""BiRefNet-lite ince ayar (fine-tune) — beyaz fonlu parfüm görselleri için.

Kurulum (GPU'lu makinede, ör. RTX 4060):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  pip install "transformers>=4.40" timm kornia einops pillow numpy

Çalıştırma:
  python egit.py --veri ../veri-seti --cikis ../model --epok 15
  (bellek yetmezse: --boyut 640 --batch 1  ya da  --omurga-dondur)

Notlar:
* Model eval() modunda eğitilir (BatchNorm istatistikleri dondurulur, küçük batch'te daha kararlı);
  gradyanlar normal akar. BiRefNet'in eval çıktısı tahmin listesi, son eleman tam çözünürlüklü logit.
* Kayıp = kenar bandı ağırlıklı BCE + IoU. Kenar bandı x5 ağırlık: asıl hata cam uçlarında.
* En iyi model val "kenar IoU"suna göre seçilir (tüm IoU zaten ~%98, farkı kenar gösterir).
"""
import argparse, glob, os, random, time, json
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class Pairs(Dataset):
    def __init__(self, root, size):
        self.ims = sorted(glob.glob(os.path.join(root, 'im', '*.jpg')))
        self.root, self.size = root, size
        if not self.ims: raise SystemExit(f'{root}/im içinde görsel yok')

    def __len__(self): return len(self.ims)

    def __getitem__(self, i):
        p = self.ims[i]
        g = os.path.join(self.root, 'gt', os.path.splitext(os.path.basename(p))[0] + '.png')
        im = Image.open(p).convert('RGB').resize((self.size, self.size), Image.BILINEAR)
        gt = Image.open(g).convert('L').resize((self.size, self.size), Image.BILINEAR)
        x = (torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1) - MEAN) / STD
        y = torch.from_numpy(np.asarray(gt, np.float32) / 255)[None]
        return x, y


def edge_band(y, k=15):
    """GT etrafında ~k px kenar bandı (0/1)."""
    mx = F.max_pool2d(y, k, 1, k // 2); mn = -F.max_pool2d(-y, k, 1, k // 2)
    return ((mx - mn) > 0.05).float()


def loss_fn(logit, y):
    band = edge_band(y)
    w = 1 + 4 * band
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction='none') * w).sum() / w.sum()
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3)); union = (p + y - p * y).sum((1, 2, 3))
    iou = (1 - (inter + 1) / (union + 1)).mean()
    return bce + iou


def forward(model, x):
    out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[-1]
        if isinstance(out, (list, tuple)): out = out[-1]
    if out.shape[-2:] != x.shape[-2:]:
        out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
    return out


@torch.no_grad()
def evaluate(model, dl, dev, amp):
    ious, bious = [], []
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            p = torch.sigmoid(forward(model, x)).float()
        pb, yb = (p > 0.5).float(), (y > 0.5).float()
        band = edge_band(y)
        for i in range(x.shape[0]):
            inter = (pb[i] * yb[i]).sum(); uni = ((pb[i] + yb[i]) > 0).float().sum()
            ious.append((inter / uni.clamp(min=1)).item())
            b = band[i] > 0
            bi = (pb[i][b] * yb[i][b]).sum(); bu = ((pb[i][b] + yb[i][b]) > 0).float().sum()
            bious.append((bi / bu.clamp(min=1)).item())
    return float(np.mean(ious)), float(np.mean(bious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--veri', required=True); ap.add_argument('--cikis', required=True)
    ap.add_argument('--model', default='ZhengPeng7/BiRefNet_lite')
    ap.add_argument('--boyut', type=int, default=768); ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--epok', type=int, default=15); ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--omurga-dondur', action='store_true', help='backbone dondur (daha az bellek, daha hızlı)')
    ap.add_argument('--isci', type=int, default=4)
    ap.add_argument('--baslangic', help='önceki en_iyi.pth: sıfırdan değil buradan devam et')
    a = ap.parse_args()
    assert a.boyut % 32 == 0, '--boyut 32\'nin katı olmalı'
    os.makedirs(a.cikis, exist_ok=True)
    torch.manual_seed(0); random.seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); amp = dev.type == 'cuda'  # mps = Apple Silicon Mac
    print('cihaz:', dev, torch.cuda.get_device_name(0) if amp else '')

    from transformers import AutoModelForImageSegmentation
    model = AutoModelForImageSegmentation.from_pretrained(a.model, trust_remote_code=True)
    if a.baslangic:
        model.load_state_dict(torch.load(a.baslangic, map_location='cpu')); print('başlangıç ağırlığı:', a.baslangic)
    model = model.to(dev)
    model.eval()  # BN dondur
    if a.omurga_dondur and hasattr(model, 'bb'):
        for p in model.bb.parameters(): p.requires_grad = False
        print('backbone donduruldu')
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)

    tr = DataLoader(Pairs(os.path.join(a.veri, 'train'), a.boyut), batch_size=a.batch, shuffle=True, num_workers=a.isci, drop_last=True, pin_memory=amp)
    va = DataLoader(Pairs(os.path.join(a.veri, 'val'), a.boyut), batch_size=1, num_workers=a.isci)
    steps = a.epok * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    iou0, biou0 = evaluate(model, va, dev, amp)
    print(f'başlangıç (eğitimsiz) val IoU {iou0:.4f}  kenar-IoU {biou0:.4f}')
    best, log = biou0, [dict(epok=0, iou=iou0, kenar_iou=biou0)]
    for ep in range(1, a.epok + 1):
        t0, tot = time.time(), 0.0
        for k, (x, y) in enumerate(tr):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logit = forward(model, x)
            loss = loss_fn(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            if k % 100 == 0: print(f'  ep{ep} {k}/{len(tr)} loss {loss.item():.4f}', flush=True)
        iou, biou = evaluate(model, va, dev, amp)
        log.append(dict(epok=ep, kayip=tot / len(tr), iou=iou, kenar_iou=biou, sure_sn=round(time.time() - t0)))
        print(f'epok {ep}: kayıp {tot / len(tr):.4f}  val IoU {iou:.4f}  kenar-IoU {biou:.4f}  ({time.time() - t0:.0f} sn)')
        torch.save(model.state_dict(), os.path.join(a.cikis, 'son.pth'))  # her durumda: son epok
        if biou > best:
            best = biou; torch.save(model.state_dict(), os.path.join(a.cikis, 'en_iyi.pth')); print('  -> en iyi kaydedildi')
        json.dump(dict(model=a.model, boyut=a.boyut, log=log), open(os.path.join(a.cikis, 'egitim_log.json'), 'w'), indent=1)
    if not os.path.exists(os.path.join(a.cikis, 'en_iyi.pth')):
        # --baslangic ile hiçbir epok başlangıcı geçemediyse: son epoğu en_iyi olarak bırak, uyar
        import shutil; shutil.copy(os.path.join(a.cikis, 'son.pth'), os.path.join(a.cikis, 'en_iyi.pth'))
        print("UYARI: hiçbir epok başlangıç modelini val kenar-IoU skorunda geçemedi; en_iyi.pth = son epok")
    print(f'bitti. en iyi kenar-IoU {best:.4f} (başlangıç {biou0:.4f})')


if __name__ == '__main__':
    main()
