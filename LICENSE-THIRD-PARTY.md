<!-- Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL) -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# License Exceptions and Third-Party Notices

Third-party dependencies used by this repository may have licenses different
from `AGPL-3.0-or-later`.

### ONNX Runtime (binary distribution)
GitHub: [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)

Description: Runtime engine for executing ONNX models, used for depth inference
execution.

Folder: `thirdparty/onnxruntime-linux-x64-gpu-1.22.0`

Copyright and license:
```
Copyright (c) Microsoft Corporation

MIT License
```

Additional third-party attributions used by ONNX Runtime are provided by the
upstream distribution in:
`thirdparty/onnxruntime-linux-x64-gpu-1.22.0/ThirdPartyNotices.txt`.

### MAST3R model weights
GitHub: [naver/mast3r](https://github.com/naver/mast3r)

Description: Model and checkpoint-derived ONNX assets for monocular 3D
reconstruction used by this module.

Folder: `assets/mast3r_onnx_model`

Copyright and license:
```
Copyright (C) 2024-present Naver Corporation.

CC-BY-NC-SA-4.0
```

Additional usage terms for checkpoints are documented upstream in
`CHECKPOINTS_NOTICE`:
<https://github.com/naver/mast3r>.

### VGGT ONNX model weights
Hugging Face: [akretz/VGGT-1B-onnx](https://huggingface.co/akretz/VGGT-1B-onnx)

Description: ONNX export of the VGGT model used for depth/geometry inference.

Folder: `assets/vggt_onnx_model`

Copyright and license:
```
Based on facebook/VGGT-1B.

CC-BY-NC-4.0
```

Upstream VGGT repository and license details:
- GitHub: [facebookresearch/vggt](https://github.com/facebookresearch/vggt)
- License: [VGGT LICENSE.txt](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt)

### Depth Anything V2 model weights
GitHub: [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)

Description: Model checkpoints and ONNX-derived assets for monocular depth
estimation used by this module.

Folder: `assets/depth_anything_v2_onnx_model`

Copyright and license:
```
Depth Anything V2 code repository: Apache-2.0

Checkpoint licenses are model-dependent:
- Depth-Anything-V2-Small: Apache-2.0
- Depth-Anything-V2-Base/Large/Giant: CC-BY-NC-4.0
```

Upstream license notes:
<https://github.com/DepthAnything/Depth-Anything-V2#license>
