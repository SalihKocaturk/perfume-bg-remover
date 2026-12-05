"""Perfume BG Remover (Parfüm Fon Silici): parfüm fotoğraflarının beyaz fonunu silen masaüstü uygulaması.

Kendi penceresinde açılır (Edge uygulama modu), konsol yok. Model yüklenirken adım listesi gösterir.
Arayüz dilleri: Türkçe, English, Deutsch, Français (arayuz.html içinde).
Ön kontrol: fotoğraf beyaz fonda çekilmemişse (temizle.fon_beyaz_orani) sonuç kontrol listesine düşer.
Çıktılar: Resimler\\Perfume BG Remover\\ready  ve  Resimler\\Perfume BG Remover\\review
Kayıt dosyası: %LOCALAPPDATA%\\FonSilici\\kayit.txt

Geliştirirken:  python app.py            (model klasörü: ./model, hazirla.py üretir)
                python app.py --deneme   (model yüklemeden arayüzü dene)
"""
import io, json, os, socket, subprocess, sys, threading, time, traceback, urllib.parse, zipfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

SURUM = '1.2.0'
AD = 'Perfume BG Remover'
DONDURULMUS = getattr(sys, 'frozen', False)
KAYNAK = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(os.environ.get('LOCALAPPDATA', os.path.expanduser('~')), 'FonSilici')
os.makedirs(VERI, exist_ok=True)
KAYIT = os.path.join(VERI, 'kayit.txt')
if DONDURULMUS or sys.stdout is None:  # pencere uygulamasında stdout yok -> dosyaya yaz
    sys.stdout = sys.stderr = open(KAYIT, 'a', buffering=1, encoding='utf-8')
print(f'\n--- {AD} {SURUM} başlıyor {time.strftime("%Y-%m-%d %H:%M:%S")}')


def resimler_klasoru():
    try:
        import ctypes, uuid
        from ctypes import wintypes
        fid = uuid.UUID('{33E28130-4E1E-4676-835A-98395C3BC3BB}')  # FOLDERID_Pictures (OneDrive'a taşınmışsa da doğru yer)
        guid = (ctypes.c_byte * 16).from_buffer_copy(fid.bytes_le)
        p = wintypes.LPWSTR()
        if ctypes.windll.shell32.SHGetKnownFolderPath(guid, 0, None, ctypes.byref(p)) == 0:
            yol = p.value; ctypes.windll.ole32.CoTaskMemFree(p); return yol
    except Exception:
        pass
    return os.path.join(os.path.expanduser('~'), 'Pictures')


CIKIS = os.path.join(resimler_klasoru(), AD)
KLASOR = dict(hazir='ready', kontrol='review')  # durum -> klasör adı (dilden bağımsız)
DENEME = '--deneme' in sys.argv
BOYUT = 768

# ---------------------------------------------------------------- yükleme durumu
# adım adları ve '@' ile başlayan notlar arayüzde çevrilir
ADIMLAR = [dict(ad='ortam', durum='bekliyor', not_=''),
           dict(ad='gpu', durum='bekliyor', not_=''),
           dict(ad='model', durum='bekliyor', not_=''),
           dict(ad='isinma', durum='bekliyor', not_='')]
DURUM = dict(hazir=False, hata=None, adimlar=ADIMLAR, baslangic=time.time())
TAHMIN = None
KILIT = threading.Lock()


def adim(i, durum, not_=None):
    ADIMLAR[i]['durum'] = durum
    if not_ is not None: ADIMLAR[i]['not_'] = not_
    print(f'adım {i} {ADIMLAR[i]["ad"]}: {durum} {ADIMLAR[i]["not_"]}')


def yukle():
    global TAHMIN
    try:
        if DENEME:
            import numpy as np
            for i, n in enumerate(['@deneme', '@deneme', '@deneme', '']):
                adim(i, 'calisiyor'); time.sleep(1.5); adim(i, 'tamam', n)

            def sahte(im):
                g = np.asarray(im.convert('L'), np.float32)
                return np.clip((245 - g) / 20, 0, 1)
            TAHMIN = sahte; DURUM['hazir'] = True; return

        adim(0, 'calisiyor')
        t = time.time()
        import numpy as np, torch, torch.nn.functional as F
        from PIL import Image
        adim(0, 'tamam', f'{time.time() - t:.0f} s')

        adim(1, 'calisiyor')
        if torch.cuda.is_available():
            dev = torch.device('cuda'); adim(1, 'tamam', torch.cuda.get_device_name(0).replace('NVIDIA GeForce ', ''))
        else:
            dev = torch.device('cpu'); adim(1, 'uyari', '@cpu')
        amp = dev.type == 'cuda'

        adim(2, 'calisiyor')
        t = time.time()
        from birefnet_model.birefnet import BiRefNet
        model = BiRefNet.from_pretrained(os.path.join(KAYNAK, 'model'))
        model.to(dev).eval()
        if amp: model.half()
        adim(2, 'tamam', f'{time.time() - t:.0f} s')

        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

        def tahmin(im):
            W, H = im.size
            x = (torch.from_numpy(np.asarray(im.resize((BOYUT, BOYUT), Image.BILINEAR), np.float32) / 255).permute(2, 0, 1) - mean) / std
            x = x[None].to(dev)
            if amp: x = x.half()
            with torch.no_grad():
                out = model(x)
                while isinstance(out, (list, tuple)): out = out[-1]
                return torch.sigmoid(F.interpolate(out.float(), size=(H, W), mode='bilinear', align_corners=False))[0, 0].cpu().numpy()

        adim(3, 'calisiyor')
        t = time.time()
        tahmin(Image.new('RGB', (BOYUT, BOYUT), 'white'))  # ilk çalıştırma yavaştır, kullanıcı beklemesin
        adim(3, 'tamam', f'{time.time() - t:.1f} s')
        TAHMIN = tahmin; DURUM['hazir'] = True
    except Exception as e:
        traceback.print_exc()
        for a in ADIMLAR:
            if a['durum'] == 'calisiyor': a['durum'] = 'hata'
        DURUM['hata'] = f'{type(e).__name__}: {e}'


def guven(p):
    import numpy as np
    from scipy import ndimage as ndi
    hard = p > 0.5
    if not hard.any(): return 0.0
    band = ndi.binary_dilation(hard, iterations=4) & ~ndi.binary_erosion(hard, iterations=4)
    return float(1 - ((p > 0.1) & (p < 0.9) & band).sum() / max(band.sum(), 1))


def isle(veri, ad, esik):
    import numpy as np
    from PIL import Image, ImageOps
    from temizle import temizle, fon_beyaz_orani, FON_ESIK
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(veri))).convert('RGB')
    t = time.time()
    fon = fon_beyaz_orani(np.asarray(im))  # ön kontrol: beyaz fonda mı çekilmiş
    with KILIT:
        p = TAHMIN(im)
    skor = guven(p)
    fon_beyaz = fon >= FON_ESIK
    durum = 'kontrol' if skor < esik or not fon_beyaz else 'hazir'
    klasor = os.path.join(CIKIS, KLASOR[durum]); os.makedirs(klasor, exist_ok=True)
    kok = os.path.splitext(os.path.basename(ad))[0] or 'gorsel'
    hedef, n = os.path.join(klasor, kok + '.png'), 1
    while os.path.exists(hedef):
        n += 1; hedef = os.path.join(klasor, f'{kok}_{n}.png')
    Image.fromarray(temizle(np.asarray(im), p)).save(hedef)
    return dict(ad=ad, dosya=os.path.relpath(hedef, CIKIS).replace(os.sep, '/'), guven=round(skor, 4),
                durum=durum, fon_beyaz=fon_beyaz, fon_orani=round(fon, 3), sure=round(time.time() - t, 2))


def guvenli_yol(rel):
    tam = os.path.realpath(os.path.join(CIKIS, rel))
    return tam if tam.startswith(os.path.realpath(CIKIS) + os.sep) and os.path.isfile(tam) else None


# ---------------------------------------------------------------- otomatik güncelleme
# Açılışta GitHub'daki son Release'e bakar. Gönderilen tek şey sürüm sorgusudur, kişisel veri yok.
# Kullanıcı onaylarsa Setup.exe'yi indirir, /SILENT kurar; kurulum bitince uygulama yeniden açılır.
REPO = 'SalihKocaturk/perfume-bg-remover'
GUNCEL_TEST = '--guncelleme-deneme' in sys.argv  # test: her sürümü "yeni" say, indir ama kurma
GUNCEL = dict(durum='yok', surum=None, boyut=0, inen=0, url=None, sayfa=None, hata=None)
GUNCEL_DIZIN = os.path.join(VERI, 'guncelleme')


def surum_tuple(s):
    try: return tuple(int(x) for x in s.lstrip('vV').split('.')[:3])
    except Exception: return (0,)


def guncelleme_bak():
    import urllib.request
    try:
        istek = urllib.request.Request(f'https://api.github.com/repos/{REPO}/releases/latest',
                                       headers={'User-Agent': f'PerfumeBGRemover/{SURUM}', 'Accept': 'application/vnd.github+json'})
        son = json.loads(urllib.request.urlopen(istek, timeout=8).read())
        yeni = son.get('tag_name', '')
        kur = next((a for a in son.get('assets', []) if a['name'].lower().endswith('.exe') and 'setup' in a['name'].lower()), None)
        if kur and (GUNCEL_TEST or surum_tuple(yeni) > surum_tuple(SURUM)):
            GUNCEL.update(durum='var', surum=yeni.lstrip('vV'), boyut=kur['size'], url=kur['browser_download_url'], sayfa=son.get('html_url'))
        print('güncelleme kontrolü:', yeni, '->', GUNCEL['durum'])
    except Exception as e:
        print('güncelleme kontrolü yapılamadı (internet yok olabilir):', e)


def guncelleme_indir():
    import urllib.request
    GUNCEL.update(durum='iniyor', inen=0, hata=None)
    try:
        os.makedirs(GUNCEL_DIZIN, exist_ok=True)
        for eski in os.listdir(GUNCEL_DIZIN):  # yarım kalmış / eski kurulumlar
            try: os.remove(os.path.join(GUNCEL_DIZIN, eski))
            except OSError: pass
        hedef = os.path.join(GUNCEL_DIZIN, f'PerfumeBGRemover-Setup-{GUNCEL["surum"]}.exe')
        istek = urllib.request.Request(GUNCEL['url'], headers={'User-Agent': f'PerfumeBGRemover/{SURUM}'})
        with urllib.request.urlopen(istek, timeout=30) as yanit, open(hedef + '.part', 'wb') as f:
            while True:
                parca = yanit.read(1 << 20)
                if not parca: break
                f.write(parca); GUNCEL['inen'] += len(parca)
        if GUNCEL['inen'] != GUNCEL['boyut']:
            raise IOError(f'eksik indirme: {GUNCEL["inen"]} / {GUNCEL["boyut"]} bayt')
        os.replace(hedef + '.part', hedef)
        if GUNCEL_TEST:
            GUNCEL['durum'] = 'indi'; print('güncelleme indirildi (deneme modu, kurulmadı):', hedef); return
        GUNCEL['durum'] = 'kuruluyor'
        print('güncelleme kuruluyor:', hedef)
        subprocess.Popen([hedef, '/SILENT', '/SUPPRESSMSGBOXES', '/NORESTART'], close_fds=True)
        threading.Timer(3, lambda: os._exit(0)).start()  # arayüz "kuruluyor" mesajını görsün, sonra kapan
    except Exception as e:
        traceback.print_exc()
        GUNCEL.update(durum='hata', hata=str(e))


# ---------------------------------------------------------------- sunucu
SON_NABIZ = [time.time()]


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def gonder(self, kod, govde, tur='application/json; charset=utf-8', ek=None):
        if isinstance(govde, str): govde = govde.encode('utf-8')
        self.send_response(kod)
        self.send_header('Content-Type', tur); self.send_header('Content-Length', str(len(govde)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (ek or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(govde)

    def govde(self):
        return self.rfile.read(int(self.headers.get('Content-Length', 0)))

    def do_GET(self):
        yol = urllib.parse.urlparse(self.path).path
        if yol == '/':
            with open(os.path.join(KAYNAK, 'arayuz.html'), encoding='utf-8') as f:
                return self.gonder(200, f.read(), 'text/html; charset=utf-8')
        if yol.startswith('/ikonlar/') and yol.count('/') == 2:
            tam = os.path.join(KAYNAK, 'ikonlar', os.path.basename(yol))
            if not os.path.isfile(tam): return self.gonder(404, '{}')
            with open(tam, 'rb') as f: return self.gonder(200, f.read(), 'image/png')
        if yol == '/manifest.json':
            return self.gonder(200, json.dumps(dict(name=AD, short_name=AD, display='standalone',
                background_color='#141415', theme_color='#141415', start_url='/',
                icons=[dict(src=f'/ikonlar/ikon-{n}.png', sizes=f'{n}x{n}', type='image/png') for n in (192, 256, 512)]), ensure_ascii=False),
                'application/manifest+json; charset=utf-8')
        if yol == '/durum':
            return self.gonder(200, json.dumps(dict(DURUM, sure=round(time.time() - DURUM['baslangic']), surum=SURUM,
                                                    cikis=CIKIS, deneme=DENEME), ensure_ascii=False))
        if yol == '/guncelleme':
            return self.gonder(200, json.dumps({k: GUNCEL[k] for k in ('durum', 'surum', 'boyut', 'inen', 'sayfa', 'hata')}))
        if yol.startswith('/cikti/'):
            tam = guvenli_yol(urllib.parse.unquote(yol[len('/cikti/'):]))
            if not tam: return self.gonder(404, '{}')
            with open(tam, 'rb') as f: return self.gonder(200, f.read(), 'image/png')
        self.gonder(404, '{}')

    def do_POST(self):
        SON_NABIZ[0] = time.time()
        if self.path == '/nabiz':
            return self.gonder(200, '{}')
        if self.path == '/isle':
            ad = urllib.parse.unquote(self.headers.get('X-Dosya', 'gorsel.jpg'))
            veri = self.govde()
            if not DURUM['hazir']: return self.gonder(503, json.dumps(dict(ad=ad, hata='@hazir_degil')))
            try:
                esik = float(self.headers.get('X-Esik', '0.65'))
                return self.gonder(200, json.dumps(isle(veri, ad, esik), ensure_ascii=False))
            except Exception as e:
                traceback.print_exc()
                return self.gonder(400, json.dumps(dict(ad=ad, hata='@okunamadi' if 'identify' in str(e) else str(e)), ensure_ascii=False))
        if self.path == '/guncelle':
            if GUNCEL['durum'] in ('var', 'hata') and GUNCEL['url']:
                threading.Thread(target=guncelleme_indir, daemon=True).start()
            return self.gonder(200, '{}')
        if self.path == '/zip':
            tampon = io.BytesIO()
            with zipfile.ZipFile(tampon, 'w', zipfile.ZIP_STORED) as z:
                for rel in json.loads(self.govde() or b'[]'):
                    tam = guvenli_yol(rel)
                    if tam: z.write(tam, rel)
            return self.gonder(200, tampon.getvalue(), 'application/zip')
        if self.path in ('/klasor', '/kayit'):
            hedef = CIKIS if self.path == '/klasor' else KAYIT
            if self.path == '/klasor': os.makedirs(CIKIS, exist_ok=True)
            os.startfile(hedef)
            return self.gonder(200, '{}')
        self.gonder(404, '{}')


def edge_bul():
    for k in ('PROGRAMFILES(X86)', 'PROGRAMFILES', 'LOCALAPPDATA'):
        p = os.path.join(os.environ.get(k, ''), 'Microsoft', 'Edge', 'Application', 'msedge.exe')
        if os.path.exists(p): return p


def pencere_ac(url):
    """Edge'i adres çubuğu olmayan uygulama penceresi olarak açar. Pencere kapanınca uygulama da kapanır."""
    edge = edge_bul()
    if not edge:
        import webbrowser; webbrowser.open(url); return None
    return subprocess.Popen([edge, f'--app={url}', f'--user-data-dir={os.path.join(VERI, "pencere")}',
                             '--window-size=1320,880', '--no-first-run', '--no-default-browser-check',
                             '--disable-features=Translate,msEdgeSidebarV2', '--disable-sync'])


AUMID = 'PerfumeBGRemover.App'


def pencere_ikonu():
    """Edge uygulama penceresi görev çubuğunda sayfanın küçük favicon'unu büyütüp bulanık gösteriyor.
    Pencereye kendi AppUserModelID'mizi ve exe'deki yüksek çözünürlüklü ikonu veriyoruz; görev çubuğu artık onu kullanır.
    Başlat menüsü kısayolu da aynı AUMID'ye sahip (kurulum.iss), sabitlenince aynı ikon görünür."""
    try:
        import win32gui, win32con
        from win32com.propsys import propsys, pscon
    except Exception as e:
        print('pencere ikonu: pywin32 yok', e); return
    exe = sys.executable if DONDURULMUS else None
    ico = os.path.join(KAYNAK, 'ikon.ico')
    kaynak = f'{exe},0' if exe else ico

    def bul():
        bulunan = []
        def gez(h, _):
            if win32gui.IsWindowVisible(h) and win32gui.GetClassName(h).startswith('Chrome_WidgetWin') \
                    and AD in win32gui.GetWindowText(h):
                bulunan.append(h)
        win32gui.EnumWindows(gez, None)
        return bulunan

    ayarlanan = set()
    for _ in range(120):  # pencere açılana kadar en fazla ~60 sn bekle, sonra bir süre daha tekrar uygula
        for h in bul():
            try:
                ps = propsys.SHGetPropertyStoreForWindow(h, propsys.IID_IPropertyStore)
                ps.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(AUMID))
                ps.SetValue(pscon.PKEY_AppUserModel_RelaunchIconResource, propsys.PROPVARIANTType(kaynak))
                ps.SetValue(pscon.PKEY_AppUserModel_RelaunchDisplayNameResource, propsys.PROPVARIANTType(AD))
                if exe: ps.SetValue(pscon.PKEY_AppUserModel_RelaunchCommand, propsys.PROPVARIANTType(f'"{exe}"'))
                ps.Commit()
                if os.path.isfile(ico):
                    for tur, boy in ((win32con.ICON_BIG, 256), (win32con.ICON_SMALL, 32)):
                        hi = win32gui.LoadImage(0, ico, win32con.IMAGE_ICON, boy, boy, win32con.LR_LOADFROMFILE)
                        win32gui.SendMessage(h, win32con.WM_SETICON, tur, hi)
                if h not in ayarlanan: print('pencere ikonu ayarlandı', h)
                ayarlanan.add(h)
            except Exception as e:
                print('pencere ikonu ayarlanamadı:', e)
        if ayarlanan and _ > 20: break
        time.sleep(0.5)


def calisan_ornek():
    """Uygulama zaten açıksa onun adresini döndürür."""
    try:
        port = int(open(os.path.join(VERI, 'port')).read())
        with socket.create_connection(('127.0.0.1', port), timeout=0.5): pass
        import urllib.request
        if b'"surum"' in urllib.request.urlopen(f'http://127.0.0.1:{port}/durum', timeout=1).read():
            return f'http://127.0.0.1:{port}/'
    except Exception:
        return None


def main():
    url = calisan_ornek()
    if url:  # ikinci kez açıldı: modeli bir daha yükleme, ikinci sunucu da açma (port dosyası ezilmesin)
        if '--pencere-yok' in sys.argv:
            print('zaten açık, ikinci örnek başlatılmadı:', url); return
        print('zaten açık, yeni pencere:', url); pencere_ac(url); pencere_ikonu(); return
    sunucu = ThreadingHTTPServer(('127.0.0.1', 0), Isleyici)
    port = sunucu.server_address[1]
    open(os.path.join(VERI, 'port'), 'w').write(str(port))
    url = f'http://127.0.0.1:{port}/'
    print('adres:', url, '| çıktılar:', CIKIS)
    threading.Thread(target=yukle, daemon=True).start()
    if '--guncelleme-yok' not in sys.argv:
        threading.Thread(target=guncelleme_bak, daemon=True).start()
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    if '--pencere-yok' in sys.argv:
        while True: time.sleep(3600)
    surec = pencere_ac(url)
    threading.Thread(target=pencere_ikonu, daemon=True).start()
    baslama = time.time()
    if surec is not None:
        surec.wait()
        if time.time() - baslama > 5:  # pencere kapandı
            print('pencere kapandı, çıkılıyor'); os._exit(0)
    # Edge açık bir örneğe devretti ya da tarayıcı kullanılıyor: sayfa nabız atmayı bırakınca çık
    while time.time() - SON_NABIZ[0] < 120:
        time.sleep(5)
    print('nabız yok, çıkılıyor'); os._exit(0)


if __name__ == '__main__':
    main()
