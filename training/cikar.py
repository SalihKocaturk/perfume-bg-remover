"""Eğitilmiş modelle fonsuz PNG üretir + her görsel için güven skoru verir.

  python cikar.py --girdi /yol/orijinaller --cikis /yol/fonsuz --agirlik ../model/en_iyi.pth
  --girdi: .jpg/.png/.webp içeren klasör (alt klasörler dahil)
Çıktı: <cikis>/<ad>.png (RGBA, orijinal boyutta) ve <cikis>/skorlar.csv
Fon: kenar şeridindeki beyaz oranı; 0.6 altı = beyaz fonda çekilmemiş, MANUEL'e düşer.
Skor: kenar bandındaki tahminlerin ne kadar "kararlı" olduğu (0-1). Düşük skor -> manuel kontrol kuyruğu.
"""
import argparse, glob, os, csv
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from temizle import temizle, fon_beyaz_orani, FON_ESIK

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--girdi', required=True); ap.add_argument('--cikis', required=True)
    ap.add_argument('--agirlik', help='egit.py çıktısı en_iyi.pth (vermezsen hazır model)')
    ap.add_argument('--model', default='ZhengPeng7/BiRefNet_lite'); ap.add_argument('--boyut', type=int, default=768)
    ap.add_argument('--esik', type=float, default=0.65, help='bu skorun altı manuel kuyruğa')
    ap.add_argument('--ham', action='store_true', help='son işleme yapma (ham model maskesi)')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); amp = dev.type == 'cuda'  # mps = Apple Silicon Mac
    from transformers import AutoModelForImageSegmentation
    model = AutoModelForImageSegmentation.from_pretrained(a.model, trust_remote_code=True)
    if a.agirlik: model.load_state_dict(torch.load(a.agirlik, map_location='cpu'))
    model.to(dev).eval()
    if amp: model.half()
    files = [f for e in ('jpg', 'jpeg', 'png', 'webp') for f in glob.glob(os.path.join(a.girdi, '**', f'*.{e}'), recursive=True)]
    os.makedirs(a.cikis, exist_ok=True)
    rows = []
    for i, f in enumerate(sorted(files)):
        im = Image.open(f).convert('RGB'); W, H = im.size
        x = (torch.from_numpy(np.asarray(im.resize((a.boyut, a.boyut), Image.BILINEAR), np.float32) / 255).permute(2, 0, 1) - MEAN) / STD
        x = x[None].to(dev)
        if amp: x = x.half()
        with torch.no_grad():
            out = model(x)
            while isinstance(out, (list, tuple)): out = out[-1]
            p = torch.sigmoid(F.interpolate(out.float(), size=(H, W), mode='bilinear', align_corners=False))[0, 0].cpu().numpy()
        # güven: kenar bandında (0.05<p<0.95 civarı) kararsız piksel oranı
        hard = p > 0.5
        band = np.zeros_like(hard)
        if hard.any():
            from scipy import ndimage as ndi
            band = ndi.binary_dilation(hard, iterations=4) & ~ndi.binary_erosion(hard, iterations=4)
        unsure = ((p > 0.1) & (p < 0.9) & band).sum() / max(band.sum(), 1)
        score = float(1 - unsure)
        rel = os.path.relpath(f, a.girdi); name = os.path.splitext(rel.replace(os.sep, '__'))[0]
        rgba = np.dstack([np.asarray(im), (p * 255).round().astype(np.uint8)]) if a.ham else temizle(np.asarray(im), p)
        Image.fromarray(rgba).save(os.path.join(a.cikis, name + '.png'))
        fon = fon_beyaz_orani(np.asarray(im))
        rows.append([rel, round(score, 4), 'MANUEL' if score < a.esik or fon < FON_ESIK else 'ok', round(fon, 3)])
        if i % 200 == 0: print(f'{i}/{len(files)}', flush=True)
    with open(os.path.join(a.cikis, 'skorlar.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh, delimiter=';'); w.writerow(['dosya', 'guven', 'durum', 'fon_beyaz']); w.writerows(sorted(rows, key=lambda r: r[1]))
    n = sum(r[2] == 'MANUEL' for r in rows)
    print(f'{len(rows)} görsel, {n} tanesi manuel kuyruğa (eşik {a.esik})')


if __name__ == '__main__':
    main()
