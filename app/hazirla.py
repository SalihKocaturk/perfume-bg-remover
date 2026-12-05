"""Hazır BiRefNet_lite + senin ince ayarlı ağırlıkların -> ./model (uygulamaya gömülecek klasör).

  python hazirla.py ../en_iyi.zip        (en_iyi.pth de olur; tarayıcı uzantıyı .zip yapmış olabilir)
"""
import sys, os, torch
from huggingface_hub import snapshot_download
from birefnet_model.birefnet import BiRefNet

agirlik = sys.argv[1]
model = BiRefNet.from_pretrained(snapshot_download('ZhengPeng7/BiRefNet_lite'))
sd = torch.load(agirlik, map_location='cpu')
eksik, fazla = model.load_state_dict(sd, strict=True), None
hedef = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
model.save_pretrained(hedef, safe_serialization=True)
print('kaydedildi:', hedef, os.listdir(hedef))
