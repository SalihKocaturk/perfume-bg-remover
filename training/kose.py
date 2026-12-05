"""Köşe tespiti + kenar oturtma.
1) Model maskesinin dış konturu -> az köşeli çokgen (approxPolyDP)
2) Her kenar için, kenara dik doğrultuda dışarı doğru orijinal görselin parlaklık profilini çıkar,
   profil kenar BOYUNCA medyanla birleştirilir -> JPEG gürültüsü (rastgele) söner, cam çizgisi (süreklidir) kalır.
3) Kenar, profilde fondan ayrışan en dış noktaya kaydırılır. Komşu kenarların kesişimi yeni köşe olur."""
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi

ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

def bilinear(img, x, y):
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def clean_mask(alpha):
    m = alpha > 127
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ell(5)).astype(bool)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        sz = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, [i + 1 for i in range(n) if sz[i] >= 0.01 * m.sum()])
    return m

def line_intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-3: return None
    t = np.linalg.solve(A, p2 - p1)[0]
    return p1 + t * d1

def snap_polygon(poly, white, bgv, max_out=8, step=0.5, thr=1.5, min_len=6, bright_inner=215):
    """poly: (N,2) saat yönü bağımsız; dışa normal alan işaretinden bulunur."""
    N = len(poly)
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    sgn = 1 if area > 0 else -1   # görüntü koordinatlarında (y aşağı) dış normal yönü
    offs = np.arange(-1, max_out + 4 + step, step)
    shifts = np.full(N, np.nan); dirs = []; normals = []
    for i in range(N):
        a, b = poly[i].astype(float), poly[(i + 1) % N].astype(float)
        v = b - a; L = np.hypot(*v); d = v / (L + 1e-9)
        nrm = sgn * np.array([d[1], -d[0]])
        dirs.append(d); normals.append(nrm)
        if L < min_len: continue
        ts = np.arange(0.15 * L, 0.85 * L, 0.5)
        P = a[None] + ts[:, None] * d[None]                       # kenar üstü noktalar
        X = P[:, 0:1] + offs[None] * nrm[0]; Y = P[:, 1:2] + offs[None] * nrm[1]
        prof = np.median(bilinear(white, X, Y), axis=0)           # kenar boyunca medyan
        # sadece içi açık renkli kenarları kaydır (koyu/renkli şişede model zaten doğru)
        inner = np.median(bilinear(white, P[:, 0:1] - np.array([[2.5, 4.0]]) * nrm[0], P[:, 1:2] - np.array([[2.5, 4.0]]) * nrm[1]))
        if inner < bright_inner: shifts[i] = 0; continue
        inside = prof < bgv - thr
        out_idx = np.where(inside & (offs >= 0) & (offs <= max_out))[0]
        if len(out_idx) == 0: shifts[i] = 0; continue
        k = out_idx.max()
        # en dış noktadan sonrası fon olmalı (aksi halde güvenme)
        if np.all(~inside[k + 1:]): shifts[i] = offs[k] + 0.5
        else: shifts[i] = 0
    # kısa kenarlar: komşuların medyanı
    for i in range(N):
        if np.isnan(shifts[i]):
            nb = [shifts[(i + j) % N] for j in (-2, -1, 1, 2) if not np.isnan(shifts[(i + j) % N])]
            shifts[i] = np.median(nb) if nb else 0
    newpts = []
    for i in range(N):
        j = (i - 1) % N   # önceki kenar
        p_prev = poly[j] + normals[j] * shifts[j]; p_cur = poly[i] + normals[i] * shifts[i]
        x = line_intersect(p_prev, dirs[j], p_cur, dirs[i])
        lim = 1.5 * max(shifts[j], shifts[i]) + 1
        if x is None or np.hypot(*(x - poly[i])) > lim:
            x = poly[i] + (normals[j] * shifts[j] + normals[i] * shifts[i]) / 2
        newpts.append(x)
    return np.array(newpts), shifts

def detect(orig_path, png_path, eps=1.5):
    rgba = np.array(Image.open(png_path).convert('RGBA'))
    o = Image.open(orig_path).convert('RGB')
    if o.size != (rgba.shape[1], rgba.shape[0]): o = o.resize((rgba.shape[1], rgba.shape[0]), Image.LANCZOS)
    rgb = np.array(o); white = rgb.min(-1).astype(np.float32)
    edge = np.r_[white[0], white[-1], white[:, 0], white[:, -1]]
    bgv = float(np.median(edge))
    # önce yarık/delik doldurma (fix3), sonra temiz maske
    from fix3 import fix as gapfix
    filled, _ = gapfix(orig_path, png_path)
    m = clean_mask(np.array(filled)[..., 3])
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cnts:
        p = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(float)
        if len(p) < 3: continue
        if bgv >= 245:
            p, _ = snap_polygon(p, white, bgv)
        polys.append(p)
    return rgb, rgba, polys, bgv

def render(rgb, polys, shape, base_alpha=None):
    H, W = shape
    # 4x süper örnekleme ile yumuşak kenar
    S = 4; big = np.zeros((H * S, W * S), np.uint8)
    cv2.fillPoly(big, [np.round(p * S + (S - 1) / 2).astype(np.int32) for p in polys], 255, lineType=cv2.LINE_AA)
    a = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.dstack([rgb, a]))

def fix(orig_path, png_path):
    rgb, rgba, polys, bgv = detect(orig_path, png_path)
    if not polys: return Image.fromarray(rgba), dict(flag='poligon_yok')
    im = render(rgb, polys, rgb.shape[:2])
    # modelin (yarık doldurulmuş) yumuşak kenarı ile birleştir: hangisi daha opaksa
    from fix3 import fix as gapfix
    filled = np.array(gapfix(orig_path, png_path)[0])
    arr = np.array(im); arr[..., 3] = np.maximum(arr[..., 3], filled[..., 3])
    keep_model = filled[..., 3] >= arr[..., 3]
    arr[..., :3][keep_model] = filled[..., :3][keep_model]
    im = Image.fromarray(arr)
    m0 = rgba[..., 3] > 127; m1 = np.array(im)[..., 3] > 127
    return im, dict(nokta=sum(len(p) for p in polys), added_pct=round(float((m1 & ~m0).sum() / max(m0.sum(), 1)), 4), bgv=bgv)
