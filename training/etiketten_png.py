"""Onaylanan etiketlerden siteye konacak fonsuz PNG'leri üretir (277'lik liste için doğrudan çözüm).

  python3 etiketten_png.py --etiket ../etiket-araci --cikis ../site-png
Çıktı: <cikis>/<klasör adı>.png  (orijinal boyut, RGBA)
"""
import argparse, json, os
import numpy as np
from PIL import Image
from veri_cogalt import poly_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--etiket', required=True); ap.add_argument('--cikis', required=True)
    a = ap.parse_args()
    lab = json.load(open(os.path.join(a.etiket, 'etiketler.json'), encoding='utf-8'))
    meta = {i['id']: i for i in json.load(open(os.path.join(a.etiket, 'oneriler.json'), encoding='utf-8'))}
    os.makedirs(a.cikis, exist_ok=True); n = 0
    for it in lab:
        if it.get('durum') != 'onaylandi': continue
        im = np.array(Image.open(os.path.join(a.etiket, meta[it['id']]['gorsel'])).convert('RGB'))
        m = poly_mask(it['poligonlar'], it.get('delikler', []), im.shape[1], im.shape[0])
        Image.fromarray(np.dstack([im, m])).save(os.path.join(a.cikis, meta[it['id']]['ad'] + '.png')); n += 1
    print(n, 'PNG yazıldı')


if __name__ == '__main__':
    main()
