<!-- Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL) -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Depth Inference

We provide some depth inference ONNX models. Download them as follows:\
*Note: due to size, the models are saved as a tar.gz file in Google Drive.*

* **MAST3R**:

```bash
cd assets
wget -O "mast3r_onnx_model.tar.gz" "https://drive.usercontent.google.com/download?id=1zAj3QDhhwEmWy4XpxHbXcDLiv5DYPEUR&export=download&confirm=yes"
tar -xvf mast3r_onnx_model.tar.gz
rm mast3r_onnx_model.tar.gz
cd ..
```

* **DUST3R**:

```bash
cd assets
wget -O "dust3r_onnx_model.tar.gz" "https://drive.usercontent.google.com/download?id=1ei4gLADATZO_qn6tQYilYZ7BgTJwIuSe&export=download&confirm=yes"
tar -xvf dust3r_onnx_model.tar.gz
rm dust3r_onnx_model.tar.gz
cd ..
```

* **Depth Anything Model V2**:

```bash
cd assets
wget -O "depth_anything_onnx_model.tar.gz" "https://drive.usercontent.google.com/download?id=16Xlj7fCrXmhBxsPTCZxx-_WxWw5_yTyW&export=download&confirm=yes"
tar -xvf depth_anything_onnx_model.tar.gz
rm depth_anything_onnx_model.tar.gz
cd ..
```

* **VGGT**, `from <https://github.com/akretz/vggt-onnx>`_:

```bash
cd assets
mkdir -p vggt_onnx_model && cd vggt_onnx_model
wget https://huggingface.co/akretz/VGGT-1B-onnx/resolve/main/vggt.onnx
wget https://huggingface.co/akretz/VGGT-1B-onnx/resolve/main/vggt.onnx_data
cd ../..
```
