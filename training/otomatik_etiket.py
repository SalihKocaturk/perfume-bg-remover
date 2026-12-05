"""Beyaz fonlu görselde dış konturu (şeffaf cam dahil) otomatik çıkarır.

Fon rengi kenarlardan ölçülür; fondan 'tol' kadar ayrışan pikseller (hafif bulanıklaştırılmış, JPEG gürültüsü bastırılmış)
+ Canny kenarları birleştirilir, kapatılır, delikler doldurulur, küçük parçalar atılır.
"""
import numpy as np, cv2
from scipy import ndimage as ndi

ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def dis_maske(rgb, tol=7, kapat=5, min_oran=0.01):
    im = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0)
    kenar = np.concatenate([im[:3].reshape(-1, 3), im[-3:].reshape(-1, 3), im[:, :3].reshape(-1, 3), im[:, -3:].reshape(-1, 3)])
    bg = np.median(kenar, axis=0)
    fark = np.abs(im - bg).max(axis=2)
    m = fark > tol
    gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m |= cv2.Canny(gri, 20, 50) > 0
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ell(kapat)).astype(bool)
    m = ndi.binary_fill_holes(m)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ell(3)).astype(bool)
    lab, n = ndi.label(m)
    if n:
        sz = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, [i + 1 for i in range(n) if sz[i] >= min_oran * sz.max()])
    return m, bg


def poligonlar(m, eps=0.8):
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    dis, ic = [], []
    for c, h in zip(cs, hier[0] if hier is not None else []):
        p = cv2.approxPolyDP(c, eps, True)[:, 0, :]
        if len(p) < 3 or cv2.contourArea(c) < 30: continue
        (ic if h[3] >= 0 else dis).append([[round(float(x), 1), round(float(y), 1)] for x, y in p])
    return dis, ic


def govde_kilifi(m, ac=7, oran=0.75):
    """Tek şişelik görseller için: küçük çıkıntıları at; boyundan sonra gövdenin başladığı satırdan (genişlik >= en geniş satırın
    'oran'ı) aşağısını dışbükey kılıfla tamamla. Kopmuş cam dibi gibi alttaki parçalar da kılıfa girer.
    Gövdenin üstü (kapak, boyun) olduğu gibi kalır. Kutu + şişe yan yana olan görsellerde KULLANMA."""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ell(ac)).astype(bool)
    xs = [np.where(r)[0] for r in m]
    gen = np.array([(x[-1] - x[0] + 1) if len(x) else 0 for x in xs])
    if gen.max() == 0: return m
    ys = np.where(gen > 0)[0]; y0, h = ys[0], ys[-1] - ys[0]
    ara = np.arange(y0 + int(0.1 * h), y0 + int(0.6 * h))
    boyun = ara[np.argmin(gen[ara])] if len(ara) else y0            # en dar satır (boyun)
    sonra = np.where(gen[boyun:] >= oran * gen.max())[0]
    ust = boyun + int(sonra[0]) if len(sonra) else boyun             # boyundan sonra gövdenin başladığı satır
    alt = m.copy(); alt[:ust] = False
    hull = cv2.convexHull(np.argwhere(alt)[:, ::-1].astype(np.int32))
    h_m = np.zeros(m.shape, np.uint8); cv2.fillPoly(h_m, [hull], 1); h_m[:ust] = 0
    return ndi.binary_fill_holes(m | h_m.astype(bool))
