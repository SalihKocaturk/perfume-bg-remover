# Third-party components

## BiRefNet (app/birefnet_model/)

Model code and base weights: BiRefNet / BiRefNet_lite by Peng Zheng et al.
https://github.com/ZhengPeng7/BiRefNet · https://huggingface.co/ZhengPeng7/BiRefNet_lite
License: MIT. The code is vendored unchanged (only imports made relative) so the app runs offline.

> Zheng, P., Gao, D., Fan, D.-P., Liu, L., Laaksonen, J., Ouyang, W., Sebe, N.
> Bilateral Reference for High-Resolution Dichotomous Image Segmentation. CAAI AIR, 2024.

The fine-tuned weights in the releases are derived from BiRefNet_lite and are distributed under the same MIT terms.

## Bundled in the Windows installer

PyTorch (BSD-3-Clause), torchvision (BSD-3-Clause), Hugging Face transformers (Apache-2.0),
timm (Apache-2.0), kornia (Apache-2.0), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), Pillow (MIT-CMU),
NVIDIA CUDA runtime libraries shipped with the PyTorch wheels (NVIDIA license).
