# Uygulamayı derler -> dist/FonSilici/   (sonra: ISCC.exe kurulum.iss)
set -e
cd "$(dirname "$0")"
AB=()
for f in .venv/Lib/site-packages/torchvision/*.pyd .venv/Lib/site-packages/torchvision/*.dll; do AB+=(--add-binary "$f;torchvision"); done
META=(); for m in transformers huggingface-hub tokenizers safetensors tqdm regex requests packaging filelock numpy pyyaml torch timm kornia; do META+=(--copy-metadata "$m"); done
.venv/Scripts/python -m PyInstaller --noconfirm --windowed --name PerfumeBGRemover --icon ikon.ico \
  --add-data "arayuz.html;." --add-data "model;model" --add-data "ikonlar;ikonlar" --add-data "ikon.ico;." "${AB[@]}" "${META[@]}" \
  --hidden-import birefnet_model.birefnet --hidden-import temizle --hidden-import win32gui --hidden-import win32com.propsys --collect-submodules birefnet_model \
  --exclude-module cv2 --exclude-module tkinter --exclude-module matplotlib --exclude-module IPython --exclude-module pandas --exclude-module tensorflow --exclude-module jax \
  app.py
