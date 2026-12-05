"""Etiketli parfüm görsellerinden eğitim veri seti üretir (çoğaltır).

Kullanım:
  python3 veri_cogalt.py --etiket ../etiket-araci --cikis ../veri-seti --kat 12
  python3 veri_cogalt.py --etiket ../etiket-araci --cikis ../veri-seti --taslak   # etiketler.json yoksa otomatik önerilerle
  python3 veri_cogalt.py ... --ekstra /yol/iyi-sonuclar                            # ek çiftler: ad.jpg + ad.png (alfa ya da gri maske)

Çıktı (DIS / BiRefNet formatı):
  veri-seti/train/im/*.jpg   veri-seti/train/gt/*.png
  veri-seti/val/im/*.jpg     veri-seti/val/gt/*.png      (doğrulama: hiç çoğaltılmamış, ayrı parfümler)

Her kaynak görselden --kat kadar varyant üretilir. Varyantlar:
  * konum / ölçek / ayna / hafif döndürme
  * BEYAZ KENAR SENTEZİ: objenin dış bandı neredeyse fon beyazına çekilir, maske AYNI kalır
    -> modelin asıl zorlandığı "beyaz cam ucu beyaz fonda" durumunu kesin etiketle öğretir
  * beyazlatma: şişenin tamamı açık/beyaz tona çekilir
  * ikili kompozit: iki parfüm yan yana, aralarında gerçek boşluk (kutu + şişe durumu)
  * yumuşak gölge: zeminde gri gölge, maskede YOK -> gölgeyi obje sanmamayı öğretir
  * küçültüp büyütme + JPEG kalite 50-95 -> sitedeki 375x500 JPEG gürültüsünün aynısı
"""
import argparse, json, os, glob, random, io
import numpy as np, cv2
from scipy import ndimage as ndi
from PIL import Image

S = 4  # poligon süper örnekleme


def poly_mask(polys, holes, w, h):
    big = np.zeros((h * S, w * S), np.uint8)
    pts = lambda ps: [np.round(np.array(p) * S + (S - 1) / 2).astype(np.int32) for p in ps if len(p) > 2]
    # her poligon AYRI doldurulur (birleşim); tek fillPoly çağrısı üst üste binen yerleri boşaltıyordu
    for p in pts(polys): cv2.fillPoly(big, [p], 255, lineType=cv2.LINE_AA)
    # kendini kesen küçük kenarların açtığı iğne deliklerini kapat (gerçek delikler 'delikler' ile çizilir)
    solid = ndi.binary_fill_holes(big > 127)
    big = np.where(solid & (big <= 127), 255, big).astype(np.uint8)
    for p in pts(holes): cv2.fillPoly(big, [p], 0, lineType=cv2.LINE_AA)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)


def load_sources(args):
    src = []
    etiket_json = os.path.join(args.etiket, 'etiketler.json')
    if os.path.exists(etiket_json) and not args.taslak:
        items = json.load(open(etiket_json, encoding='utf-8'))
        ok = [i for i in items if i.get('durum') == 'onaylandi']
        print(f'etiketler.json: {len(ok)} onaylı / {len(items)} (zor ve bekleyenler alınmadı)')
        imgs = {i['id']: i for i in json.load(open(os.path.join(args.etiket, 'oneriler.json'), encoding='utf-8'))}
        for it in ok:
            src.append((it['id'], os.path.join(args.etiket, imgs[it['id']]['gorsel']), it['poligonlar'], it.get('delikler', [])))
    else:
        items = json.load(open(os.path.join(args.etiket, 'oneriler.json'), encoding='utf-8'))
        items = [i for i in items if i['poligonlar']]
        print(f'TASLAK: etiketler.json yok/atlandı, {len(items)} otomatik öneri kullanılıyor (onaylanmamış!)')
        for it in items:
            src.append((it['id'], os.path.join(args.etiket, it['gorsel']), it['poligonlar'], []))
    out = []
    for sid, ip, polys, holes in src:
        im = np.array(Image.open(ip).convert('RGB'))
        m = poly_mask(polys, holes, im.shape[1], im.shape[0])
        out.append((sid, im, m))
    for ex in args.ekstra or []:
        n = 0
        for jp in sorted(glob.glob(os.path.join(ex, '*.jpg')) + glob.glob(os.path.join(ex, '*.jpeg'))):
            pp = os.path.splitext(jp)[0] + '.png'
            if not os.path.exists(pp): continue
            mk = Image.open(pp)
            m = np.array(mk.split()[-1] if mk.mode in ('RGBA', 'LA') else mk.convert('L'))
            im = np.array(Image.open(jp).convert('RGB'))
            if m.shape != im.shape[:2]: m = cv2.resize(m, (im.shape[1], im.shape[0]))
            out.append(('x_' + os.path.splitext(os.path.basename(jp))[0], im, m)); n += 1
        print(f'ekstra {ex}: {n} çift')
    return out


def crop(im, m, pad=2):
    ys, xs = np.where(m > 8)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, m.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, m.shape[1])
    return im[y0:y1, x0:x1].astype(np.float32), m[y0:y1, x0:x1].astype(np.float32) / 255


def white_rim(obj, a, rng):
    """Dış bandı fon beyazına yaklaştır; isteğe bağlı çok soluk dış çizgi bırak."""
    solid = (a > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 3)
    w = rng.uniform(1.5, 6.5)
    t = rng.uniform(0.75, 0.98)
    band = np.clip(1 - dist / w, 0, 1)[..., None] * (dist > 0)[..., None]
    obj = obj * (1 - band * t) + 255 * band * t
    if rng.random() < 0.6:   # cam kenarındaki soluk gri çizgi
        line = ((dist > 0) & (dist <= 1.2)).astype(np.float32)[..., None]
        obj = obj - line * rng.uniform(2, 25)
    return np.clip(obj, 0, 255)


def whiten(obj, rng):
    g = obj.mean(-1, keepdims=True)
    obj = obj * 0.5 + g * 0.5
    k = rng.uniform(0.3, 0.65)
    return obj * (1 - k) + 255 * k


def place(canvas, cm, obj, a, cx, cy):
    h, w = a.shape; H, W = cm.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    sx0, sy0, dx0, dy0 = max(0, -x0), max(0, -y0), max(0, x0), max(0, y0)
    ww, hh = min(w - sx0, W - dx0), min(h - sy0, H - dy0)
    if ww <= 0 or hh <= 0: return
    aa = a[sy0:sy0 + hh, sx0:sx0 + ww, None]
    canvas[dy0:dy0 + hh, dx0:dx0 + ww] = canvas[dy0:dy0 + hh, dx0:dx0 + ww] * (1 - aa) + obj[sy0:sy0 + hh, sx0:sx0 + ww] * aa
    cm[dy0:dy0 + hh, dx0:dx0 + ww] = np.maximum(cm[dy0:dy0 + hh, dx0:dx0 + ww], a[sy0:sy0 + hh, sx0:sx0 + ww])


def transform(obj, a, target_h, rng, flip, rot):
    s = target_h / a.shape[0]
    obj = cv2.resize(obj, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if flip: obj, a = obj[:, ::-1], a[:, ::-1]
    if rot:
        h, w = a.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1)
        c, s_ = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * s_ + w * c), int(h * c + w * s_)
        M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
        obj = cv2.warpAffine(obj, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        a = cv2.warpAffine(a, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.ascontiguousarray(np.clip(obj, 0, 255)), np.ascontiguousarray(np.clip(a, 0, 1))


def variant(src, pool, size, rng):
    _, im, m = src
    obj, a = crop(im, m)
    canvas = np.full((size, size, 3), 255, np.float32); cm = np.zeros((size, size), np.float32)
    pair = rng.random() < 0.2 and len(pool) > 1
    if rng.random() < 0.15:   # zemin gölgesi (maskede yok)
        sh = np.zeros((size, size), np.float32)
        cv2.ellipse(sh, (int(size * rng.uniform(.35, .65)), int(size * rng.uniform(.75, .92))), (int(size * rng.uniform(.15, .3)), int(size * rng.uniform(.02, .05))), 0, 0, 360, 1, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), size * 0.02) * rng.uniform(0.1, 0.3)
        canvas *= (1 - sh[..., None])
    parts = [(obj, a)]
    if pair:
        o2 = pool[rng.integers(len(pool))]
        parts.append(crop(o2[1], o2[2]))
    n = len(parts)
    th = size * rng.uniform(0.45, 0.92) / (1 if n == 1 else 1.15)
    xs = [size / 2] if n == 1 else None
    tr = []
    # tek objede ya da yan yana ikilide toplam genişlik kadraja sığsın
    ws = [al.shape[1] / al.shape[0] for _, al in parts]; rel = [1.0] + [rng.uniform(.6, 1.0)] * (n - 1)
    tot_w = sum(w * r * th for w, r in zip(ws, rel)) + (30 if n == 2 else 0)
    if tot_w > 0.94 * size: th *= 0.94 * size / tot_w
    for (o, al), r in zip(parts, rel):
        o, al = transform(o, al, th * r, rng, rng.random() < 0.3, rng.uniform(-4, 4) if rng.random() < 0.3 else 0)
        if rng.random() < 0.4: o = white_rim(o, al, rng)
        elif rng.random() < 0.2: o = whiten(o, rng)
        if rng.random() < 0.3: o = np.clip((o / 255) ** rng.uniform(0.85, 1.15) * 255, 0, 255)
        tr.append((o, al))
    if n == 2:
        gap = rng.uniform(2, 30)
        tw = tr[0][1].shape[1] + tr[1][1].shape[1] + gap
        x0 = size / 2 - tw / 2
        xs = [x0 + tr[0][1].shape[1] / 2, x0 + tr[0][1].shape[1] + gap + tr[1][1].shape[1] / 2]
    base_y = size * rng.uniform(0.45, 0.6)
    for (o, al), cx in zip(tr, xs):
        cx += rng.uniform(-0.08, 0.08) * size if n == 1 else 0
        cy = base_y if n == 1 else base_y + (th - al.shape[0]) / 2   # yan yana: tabanlar hizalı
        place(canvas, cm, o, al, cx, cy)
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:   # sitedeki küçük görsel gibi: küçült-büyüt
        f = rng.uniform(0.35, 0.6)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_CUBIC)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, 'JPEG', quality=int(rng.integers(50, 96)))
    return Image.open(buf).convert('RGB'), Image.fromarray((cm * 255).round().astype(np.uint8))


def plain(src, size):
    _, im, m = src
    h, w = m.shape; s = size * 0.88 / max(h, w)
    canvas = Image.new('RGB', (size, size), (255, 255, 255)); gt = Image.new('L', (size, size), 0)
    nw, nh = int(w * s), int(h * s); ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(Image.fromarray(im).resize((nw, nh), Image.LANCZOS), (ox, oy))
    gt.paste(Image.fromarray(m).resize((nw, nh), Image.LANCZOS), (ox, oy))
    return canvas, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--etiket', required=True); ap.add_argument('--cikis', required=True)
    ap.add_argument('--ekstra', action='append'); ap.add_argument('--kat', type=int, default=12)
    ap.add_argument('--boyut', type=int, default=768); ap.add_argument('--val', type=float, default=0.1)
    ap.add_argument('--taslak', action='store_true'); ap.add_argument('--tohum', type=int, default=7)
    ap.add_argument('--val-listesi', help='doğrulama setini sabitle: id listesi (json). Etiket eklenince val kaymasın, eski modelin gördüğü görsel doğrulamaya girmesin')
    args = ap.parse_args()
    rng = np.random.default_rng(args.tohum)
    srcs = load_sources(args)
    ids = sorted({s[0] for s in srcs}); random.Random(args.tohum).shuffle(ids)
    val_ids = set(ids[:max(1, int(len(ids) * args.val))])
    if args.val_listesi:
        val_ids = set(json.load(open(args.val_listesi))) & set(ids)
        print(f'sabit doğrulama listesi: {len(val_ids)} görsel ({args.val_listesi})')
    train = [s for s in srcs if s[0] not in val_ids]; val = [s for s in srcs if s[0] in val_ids]
    for sp in ('train/im', 'train/gt', 'val/im', 'val/gt'): os.makedirs(os.path.join(args.cikis, sp), exist_ok=True)
    for s in val:
        im, gt = plain(s, args.boyut)
        im.save(os.path.join(args.cikis, 'val/im', s[0] + '.jpg'), quality=95); gt.save(os.path.join(args.cikis, 'val/gt', s[0] + '.png'))
    n = 0
    for s in train:
        im, gt = plain(s, args.boyut)
        im.save(os.path.join(args.cikis, 'train/im', f'{s[0]}_00.jpg'), quality=95); gt.save(os.path.join(args.cikis, 'train/gt', f'{s[0]}_00.png')); n += 1
        for k in range(1, args.kat):
            im, gt = variant(s, train, args.boyut, rng)
            im.save(os.path.join(args.cikis, 'train/im', f'{s[0]}_{k:02d}.jpg'), quality=95)
            gt.save(os.path.join(args.cikis, 'train/gt', f'{s[0]}_{k:02d}.png')); n += 1
    json.dump(dict(train_kaynak=len(train), val_kaynak=len(val), train_ornek=n, taslak=bool(args.taslak or not os.path.exists(os.path.join(args.etiket, 'etiketler.json'))), val_idler=sorted(val_ids)),
              open(os.path.join(args.cikis, 'bilgi.json'), 'w'), ensure_ascii=False, indent=1)
    print(f'train: {len(train)} kaynak -> {n} örnek | val: {len(val)} kaynak')


if __name__ == '__main__':
    main()
