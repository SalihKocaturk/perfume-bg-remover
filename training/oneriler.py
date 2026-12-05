"""Tüm klasörler için otomatik köşe önerisi üretir -> parfum-egitim/etiket-araci/ içine
   oneriler.json + görseller (etiket aracı bunları okur)."""
import sys, os, glob, json, shutil
from kose import detect

src, dst = sys.argv[1], sys.argv[2]
img_dir = os.path.join(dst, 'gorseller'); os.makedirs(img_dir, exist_ok=True)
items = []
for d in sorted(glob.glob(os.path.join(src, '*/'))):
    name = os.path.basename(d.rstrip('/'))
    if not os.path.exists(d + 'orijinal.jpg'): continue
    used = [p for p in glob.glob(d + '*.png') if 'kullanilan' in p] or sorted(glob.glob(d + '*.png'))
    key = name.split(' ')[0]
    shutil.copy(d + 'orijinal.jpg', os.path.join(img_dir, key + '.jpg'))
    polys, flag = [], None
    if used:
        try:
            rgb, rgba, ps, bgv = detect(d + 'orijinal.jpg', used[0])
            polys = [[[round(float(x), 1), round(float(y), 1)] for x, y in p] for p in ps]
            if bgv < 245: flag = 'fon beyaz değil'
        except Exception as e:
            flag = f'hata: {e}'
    else:
        flag = 'model çıktısı yok, elle çiz'
    items.append(dict(id=key, ad=name, gorsel=f'gorseller/{key}.jpg', poligonlar=polys, not_=flag))
json.dump(items, open(os.path.join(dst, 'oneriler.json'), 'w'), ensure_ascii=False)
# etiket aracı file:// ile açılınca fetch çalışmaz -> script olarak da yaz
with open(os.path.join(dst, 'oneriler.js'), 'w', encoding='utf-8') as f:
    f.write('window.ONERILER = ' + json.dumps(items, ensure_ascii=False) + ';')
print(len(items), 'öneri;', sum(1 for i in items if i['not_']), 'işaretli')
