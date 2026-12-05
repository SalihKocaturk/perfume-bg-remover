"""Fonsuz parfüm görsellerinde, modelin cam kenarlarında açtığı yarık/oyuk/delikleri kapatır.
Mantık: ürün tek parça bir obje -> silüetin içinde kalan şeffaf bölgeler hata.
Gerçek boşlukları (kapak altı, iki taş arası vb.) korumak için: bölge saf beyaz VE büyükse dokunma."""
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi

ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

def ortho_fill(m):
    """Her satırda en sol-en sağ, her sütunda en üst-en alt arası (ikisinin kesişimi)."""
    def span(x):
        idx = np.arange(x.shape[1])[None, :]
        any_ = x.any(1, keepdims=True)
        lo = np.where(any_, np.argmax(x, 1)[:, None], x.shape[1])
        hi = np.where(any_, x.shape[1]-1-np.argmax(x[:, ::-1], 1)[:, None], -1)
        return (idx >= lo) & (idx <= hi)
    return span(m) & span(m.T).T

def fix(orig_path, png_path, close_k=21, white_T=254.5, gap_min_area=120):
    rgba = np.array(Image.open(png_path).convert('RGBA'))
    o = Image.open(orig_path).convert('RGB')
    if o.size != (rgba.shape[1], rgba.shape[0]): o = o.resize((rgba.shape[1], rgba.shape[0]), Image.LANCZOS)
    rgb = np.array(o)
    a = rgba[..., 3].astype(np.float32) / 255
    m = a > 0.5
    if m.sum() < 50: return Image.fromarray(rgba), dict(added_pct=0, skipped_gaps=0, flag='bos_maske')
    closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ell(close_k)).astype(bool)
    cand = (ndi.binary_fill_holes(closed | m) | ortho_fill(m)) & ~m
    # ortho_fill dış konkavlıkları da yakalar -> sadece kapatılmış silüete yakın olanlar
    cand &= cv2.dilate(closed.astype(np.uint8), ell(3)).astype(bool) | ndi.binary_fill_holes(m)
    whiteness = cv2.medianBlur(rgb.min(-1), 3).astype(np.float32)
    lab, n = ndi.label(cand)
    add = np.zeros_like(m); skipped = 0
    for i in range(1, n+1):
        c = lab == i
        if c.sum() >= gap_min_area and whiteness[c].mean() >= white_T:
            skipped += 1; continue            # büyük + saf beyaz -> gerçek boşluk
        add |= c
    out = rgba.copy()
    out[..., :3][add] = rgb[add]
    out[..., 3] = np.maximum(rgba[..., 3], (add * 255).astype(np.uint8))
    return Image.fromarray(out), dict(added_pct=round(float(add.sum()/m.sum()), 4), skipped_gaps=skipped)
