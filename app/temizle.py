"""Model maskesinin son işlemesi: beyaz fonlu ürün fotoğrafları için.

1) Kenarı netleştirir: olasılık 0.35-0.65 arası yumuşak geçişe sıkıştırılır, yarı saydam beyaz leke gider
2) Küçük kopuk parçaları atar (en büyük parçanın %2'sinden küçükler)
3) Beyaz fon karışmasını çıkarır (defringe): kenardaki yarı saydam piksellerin renginden beyaz katkıyı ayırır,
   böylece koyu zemine konunca şişe etrafında beyaz hale kalmaz
"""
import numpy as np
from scipy import ndimage as ndi


def temizle(rgb, p):
    """rgb: HxWx3 uint8, p: HxW float 0-1 -> HxWx4 uint8 (RGBA)"""
    I = rgb.astype(np.float32) / 255
    t = np.clip((p - 0.35) / 0.3, 0, 1); t = t * t * (3 - 2 * t)
    lab, n = ndi.label(t > 0.5)
    if n > 1:
        sz = ndi.sum(np.ones_like(t), lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.where(sz >= 0.02 * sz.max())[0])
        t = t * ndi.binary_dilation(keep, iterations=2)
    a = np.clip(p, 0.35, 1)[..., None]
    F = np.clip((I - (1 - a)) / a, 0, 1)
    w = np.clip((1 - p) * 2, 0, 1)[..., None]
    F = I * (1 - w) + F * w
    return (np.dstack([F, t]) * 255).round().astype(np.uint8)


FON_ESIK = 0.6  # kenar şeridinin en az %60'ı beyaz olmalı


def fon_beyaz_orani(rgb):
    """Ön kontrol: görselin kenar şeridindeki (kısa kenarın %3'ü) beyaz piksel oranı, 0-1.

    Model beyaz fonda çekilmiş ürün fotoğraflarıyla eğitildi. Oran FON_ESIK altındaysa fotoğraf
    beyaz fonda çekilmemiş demektir (masa, oda, renkli fon) ve sonuç güvenilmez.
    277 eğitim görselinde: beyaz fonlu olanların en düşüğü 0.89, gerçek ortam fotoğrafları 0.00-0.03.
    """
    a = np.asarray(rgb).astype(np.int16)
    H, W = a.shape[:2]
    b = max(3, int(min(H, W) * 0.03))
    beyaz = (a.min(-1) >= 225) & ((a.max(-1) - a.min(-1)) <= 20)
    serit = np.concatenate([beyaz[:b].ravel(), beyaz[-b:].ravel(), beyaz[:, :b].ravel(), beyaz[:, -b:].ravel()])
    return float(serit.mean())
