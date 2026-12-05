# Perfume BG Remover

A Windows desktop app that removes the white background from perfume product photos and saves clean, transparent PNGs. It runs fully offline on your own PC, using a [BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite) model fine-tuned on perfume bottles.

**[Download the installer (Releases)](https://github.com/SalihKocaturk/perfume-bg-remover/releases/latest)** · Interface in English, Türkçe, Deutsch, Français · [Türkçe özet](#türkçe)

![Before and after: original on white, a generic model, and Perfume BG Remover](docs/before-after.png)

*Both photos are from the validation set, so the model never saw them during training. On a white backdrop, the clear glass blends into the background:*
- *Top row: the generic model hollows out the bottle and keeps only the outline. Perfume BG Remover keeps the glass.*
- *Bottom row: the generic model drops the crystal cap entirely.*

![Perfume BG Remover main window](docs/app-main.png)

## Why this exists

Shops that sell perfume need hundreds of product images with a transparent background: for the web store, marketplaces, banners and dark-themed pages. Suppliers usually send photos on a white backdrop, and that is exactly where general-purpose background removers struggle with perfume:

- **Clear glass on white.** A transparent bottle on a white background is white on white. Generic models either cut the glass away (the bottle loses its base and shoulders) or keep a patch of the white backdrop inside the glass.
- **White halos.** Edge pixels are a mix of bottle and white backdrop. Put the cut-out on a dark page and a thin white ring appears around the bottle.
- **Shiny caps and thin details.** Chrome caps, crystal stoppers, ribbons and sprayer tubes are easy to clip.
- **Volume and privacy.** Cleaning hundreds of photos by hand takes days, and online services charge per image and need your product photos uploaded.

This app fixes those cases for this specific job. It uses a model fine-tuned on perfume bottles, adds a post-processing step that removes the white fringe, and puts every image it is unsure about on a review list. Nothing leaves your computer.

### Background

The model was originally built at the request of **ParfumPort**, a perfume shopping mobile app, which uses this technology for its product images. It was later developed further into this standalone desktop app. That work added the second model, the review list, the white-background check, batch mode, four interface languages and automatic updates.

## Results

The model is BiRefNet_lite (MIT), fine-tuned at 768 px on 272 hand-labelled perfume photos (augmented 12× with scale, flip, rotation, white-rim and JPEG variants). The loss is BCE weighted towards a band around the edge, plus IoU. The model is selected on **edge IoU**, the IoU measured only in a thin band around the bottle outline. Plain IoU is above 0.94 for almost any model on this data, so edge IoU is what tells the difference.

Measured on a fixed validation set of 25 photos that none of the fine-tuned models saw during training:

| Model | IoU | Edge IoU |
|---|---|---|
| BiRefNet_lite, stock | 0.943 | 0.750 |
| Fine-tuned v1 | 0.981 | 0.844 |
| **Fine-tuned v2 (this release)** | **0.982** | **0.846** |

- **v1 → v2:** v2 adds 14 transparent-glass photos that v1 never saw. It is better than v1 on 14 of the 25 validation photos.
- **Review list, full catalogue of 277 photos:** at the default threshold of 0.65, v1 flagged 22 photos for review and v2 flags 9 on confidence. 2 more are flagged only because of the background check.

  This number is optimistic, because most of those photos were used in training. Calibrate the threshold on a batch of your own new photos.

Each output also gets a **confidence score**. It is the share of pixels in the edge band where the model is sure (probability below 0.1 or above 0.9). Images under the threshold go to the review list rather than straight to "ready".

### Known limitations

- **Thick transparent glass bases** can still come out soft or slightly clipped, as on Roja-style square bottles.

  The cause is in the training labels, not the app. For a few of these bottles the label follows the liquid instead of the outer glass, so the model learned the same thing. Fixing those labels and training again (v3) is the next step.
- **White background only.** The model was trained on studio shots on white. Photos taken on a table, in a hand or in front of a coloured backdrop give unreliable results. The app detects these (next section) and warns you.
- Windows 10/11 x64 only. An NVIDIA GPU is recommended; without one it runs on the CPU, which is much slower.

## Background check

Before the model runs, the app looks at a thin strip along the image border (3% of the short side) and measures how much of it is white.

- **60% or more is white:** the photo was shot on white and goes through the normal pipeline.
- **Less than 60% is white:** the app marks the photo **"not on white"**, puts it on the review list and shows a banner explaining that photos must be shot on a white background.

In the main-window screenshot above, the last photo (a bottle held in a hand in a room) was caught this way.

On the 277 catalogue photos, every white-background shot scored at least 0.89. The five real-world photos (table, hand, room) scored 0.00 to 0.03, so the 0.6 threshold separates them cleanly.

## Using the app

1. Download `PerfumeBGRemover-Setup-x.y.z.exe` from [Releases](https://github.com/SalihKocaturk/perfume-bg-remover/releases/latest) and run it. It installs for the current user and does not need admin rights.
   - Windows SmartScreen may warn because the installer is not code-signed. Click **More info → Run anyway**.
   - The installer is about 2 GB because it bundles the PyTorch CUDA runtime and the model, so it works without Python or an internet connection.
2. Open **Perfume BG Remover**. The first start loads the model and takes 10–30 seconds.
3. Drag photos into the window (jpg, png, webp), or use **Choose folder**.
   - **Batch mode:** drop or choose a whole folder; subfolders are included and other files are skipped.
   - A progress bar shows how many are done and the time left. **Stop** cancels the rest of the queue, and **Clear list** starts over.
   - **Download all** saves every result as one ZIP.
   - On an RTX 4060 Laptop GPU, 40 photos take about 6 seconds.
4. Click a result to compare before and after with a slider, on a checker, white or black background.

![Detail view with the before/after slider](docs/app-detail.png)

Results are saved to:

```
Pictures\Perfume BG Remover\ready     confident results
Pictures\Perfume BG Remover\review    low confidence or not shot on white: check these
```

The language follows Windows and can be switched in the top bar (TR / EN / DE / FR). The log file is `%LOCALAPPDATA%\FonSilici\kayit.txt`.

### Updates

From 1.2.0 on, the app checks this repository's latest release when it starts. The request contains no personal data; it only asks which version is newest.

- If a newer version exists, a bar offers **Update**.
- The installer downloads with a progress bar, installs silently and reopens the app.
- Without an internet connection the check is skipped.
- Versions before 1.2.0 have to be updated once by hand.

## Repository layout

```
app/                 desktop app
  app.py             local HTTP server, model loading, Edge app-mode window
  arayuz.html        user interface (4 languages)
  temizle.py         mask post-processing + white-background check
  birefnet_model/    BiRefNet code (MIT), vendored so the app works offline
  hazirla.py         fine-tuned .pth -> app/model/ folder
  derle.sh           PyInstaller build
  kurulum.iss        Inno Setup installer script
training/            fine-tuning pipeline
  veri_cogalt.py     builds the augmented dataset from polygon labels
  egit.py            fine-tuning (edge-weighted loss, edge-IoU selection)
  test_et.py         compares two models on the same images
  cikar.py           batch cut-out from the command line (+ skorlar.csv)
  otomatik_etiket.py outer-contour helper for labelling on white backgrounds
  kaggle_egitim.ipynb   Kaggle notebook (T4 GPU, about 2.7 h for 6 epochs)
  sabit_val.json     ids of the fixed validation set
```

The training photos and labels are **not** included: they are brand product photos whose copyright belongs to the brands. The product photos in this README are only for showing results; all trademarks and product images belong to their owners. To train, bring your own photos and polygon labels in the same format (`etiketler.json` + `oneriler.json` + `gorseller/`).

## Building from source

```bash
cd app
python -m venv .venv
.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install "transformers>=4.40,<5" timm kornia einops pillow numpy scipy huggingface_hub safetensors pywin32 pyinstaller
.venv/Scripts/python hazirla.py path/to/perfume-bg-remover-v2.pth   # weights from the release
.venv/Scripts/python app.py            # run it
bash derle.sh                          # -> dist/PerfumeBGRemover/
ISCC.exe kurulum.iss                   # -> cikti/PerfumeBGRemover-Setup-x.y.z.exe
```

`python app.py --deneme` starts the interface with a fake mask, without loading the model.

## License

MIT, see [LICENSE](LICENSE). `app/birefnet_model/` is BiRefNet by Peng Zheng et al. (MIT); see [THIRD_PARTY.md](THIRD_PARTY.md).

---

## Türkçe

**Perfume BG Remover (Parfüm Fon Silici)**, beyaz fonda çekilmiş parfüm fotoğraflarının fonunu silip şeffaf PNG üreten bir Windows uygulamasıdır. İnternet gerektirmez; fotoğraflar bilgisayardan çıkmaz.

En üstteki önce/sonra görselinde, eğitimde hiç görülmemiş iki fotoğrafta hazır model ile bu uygulamanın sonucu yan yana duruyor.

**Hikâyesi:** Model ilk olarak parfüm alışverişi mobil uygulaması **ParfumPort**'un isteği üzerine geliştirildi. ParfumPort bu teknolojiyi ürün görsellerinde kullanıyor. Daha sonra bağımsız bir masaüstü uygulamasına dönüştürüldü ve geliştirildi: ikinci model, kontrol listesi, beyaz fon kontrolü, toplu işlem, 4 dil desteği ve otomatik güncelleme eklendi.

**Neden gerekli:** Genel amaçlı fon silicilerin parfümde zorlandığı yerler belli:

- Beyaz fon üstündeki şeffaf cam (beyaz üstünde beyaz),
- Koyu zemine konunca kenarda kalan beyaz hale,
- Parlak kapaklar.

Bu model parfüm şişeleriyle ince ayarlandı. Ayrıca beyaz haleyi temizleyen bir son işleme adımı var ve emin olmadığı görselleri kontrol listesine ayırıyor.

**Sonuçlar** (eğitimde hiç görülmemiş 25 fotoğraf):

| Model | Kenar-IoU |
|---|---|
| Hazır BiRefNet_lite | 0.750 |
| v1 | 0.844 |
| v2 (bu sürüm) | 0.846 |

277 görsellik katalogda kontrole düşen görsel sayısı v1'de 22'ydi, v2'de 9'a indi. Fon kontrolü 2 görseli daha ayırıyor.

**Fon kontrolü:** Görselin kenar şeridinin %60'ından azı beyazsa fotoğraf "fon beyaz değil" olarak işaretlenir, kontrol listesine alınır ve uyarı çıkar. Model beyaz fonlu çekimlerle eğitildiği için masa, el ya da renkli fon önündeki fotoğraflarda sonuç güvenilmez.

**Çıktılar:** `Resimler\Perfume BG Remover\ready` (hazır) ve `Resimler\Perfume BG Remover\review` (kontrol edilecek).

**Toplu işlem:** Bütün bir klasörü (alt klasörleriyle) bırakabilir ya da "Klasör seç" ile seçebilirsin. İlerleme çubuğu ve kalan süre görünür; "Hepsini indir" tüm sonuçları tek ZIP olarak verir.

**Güncelleme:** 1.2.0'dan itibaren uygulama açılışta GitHub'daki son sürüme bakar. Yeni sürüm varsa "Güncelle" çubuğu çıkar. Kurulum kendiliğinden yapılır ve uygulama yeniden açılır.

**Bilinen sınır:** Kalın şeffaf cam tabanlar hâlâ yumuşak ya da hafif kırpık çıkabiliyor. Sebebi birkaç eğitim etiketinin dış cam yerine sıvının kenarını takip etmesi. Sonraki sürümde (v3) bu etiketler düzeltilecek.
