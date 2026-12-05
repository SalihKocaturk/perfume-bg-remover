"""Eğitimde/val'de HİÇ kullanılmamış görsellerle son sınav: hazır model vs ince ayarlı model.

  python test_et.py --test ../test-seti --agirlik ../model/en_iyi.pth
  python test_et.py --test ../test-seti --agirlik ../model-v2/en_iyi.pth --onceki ../en_iyi.pth   (eski vs yeni)
  --test klasörü egit.py ile aynı düzende:  im/*.jpg  +  gt/*.png  (etiket aracından)
Çıktı: ekrana özet + <test>/test_sonuc.csv (görsel başına, en kötüden iyiye)
"""
import argparse, os, csv
import numpy as np, torch
from torch.utils.data import DataLoader
from egit import Pairs, forward, edge_band


@torch.no_grad()
def per_image(model, ds, dev, amp):
    res = []
    for i, (x, y) in enumerate(DataLoader(ds, batch_size=1)):
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            p = torch.sigmoid(forward(model, x)).float()
        pb, yb = (p > 0.5).float(), (y > 0.5).float()
        iou = ((pb * yb).sum() / ((pb + yb) > 0).float().sum().clamp(min=1)).item()
        b = edge_band(y) > 0
        biou = ((pb[b] * yb[b]).sum() / ((pb[b] + yb[b]) > 0).float().sum().clamp(min=1)).item()
        res.append((os.path.basename(ds.ims[i]), iou, biou))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True); ap.add_argument('--agirlik', required=True)
    ap.add_argument('--onceki', help='karşılaştırma için eski ağırlık (vermezsen hazır modelle kıyaslar)')
    ap.add_argument('--model', default='ZhengPeng7/BiRefNet_lite'); ap.add_argument('--boyut', type=int, default=768)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); amp = dev.type == 'cuda'
    from transformers import AutoModelForImageSegmentation
    ds = Pairs(a.test, a.boyut)
    model = AutoModelForImageSegmentation.from_pretrained(a.model, trust_remote_code=True).to(dev).eval()
    if a.onceki: model.load_state_dict(torch.load(a.onceki, map_location='cpu'))
    hazir = per_image(model, ds, dev, amp)
    model.load_state_dict(torch.load(a.agirlik, map_location='cpu'))
    bizim = per_image(model, ds, dev, amp)

    def ozet(r): return np.mean([x[1] for x in r]), np.mean([x[2] for x in r]), min(x[2] for x in r)
    for ad, r in (('eski model' if a.onceki else 'hazır model', hazir), ('yeni model', bizim)):
        m, b, w = ozet(r); print(f'{ad:12s}  IoU {m:.4f}  kenar-IoU {b:.4f}  en kötü kenar-IoU {w:.4f}')
    kotulesen = [(h[0], h[2], s[2]) for h, s in zip(hazir, bizim) if s[2] < h[2] - 0.02]
    print(f'{len(ds)} görsel; yeni modelin belirgin KÖTÜLEŞTİRDİĞİ: {len(kotulesen)}')
    for k in kotulesen[:10]: print('  ', k[0], f'{k[1]:.3f} -> {k[2]:.3f}')

    rows = sorted(((h[0], round(h[2], 4), round(s[1], 4), round(s[2], 4)) for h, s in zip(hazir, bizim)), key=lambda r: r[3])
    with open(os.path.join(a.test, 'test_sonuc.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh, delimiter=';'); w.writerow(['dosya', 'eski_kenar_iou' if a.onceki else 'hazir_kenar_iou', 'iou', 'kenar_iou']); w.writerows(rows)
    print('detay:', os.path.join(a.test, 'test_sonuc.csv'))


if __name__ == '__main__':
    main()
