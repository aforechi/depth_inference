# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# ---------------------------------------------------------------------------
# Third-party dependencies
# ---------------------------------------------------------------------------
message("-- Configuring third-party dependencies")

### -------------------------------------------------------------------------
### LOCAL INSTALLATIONS -----------------------------------------------------

# ONNX Runtime
set(ONNXRUNTIME_ROOTDIR "${CMAKE_SOURCE_DIR}/thirdparty/onnxruntime-linux-x64-gpu-1.22.0")
include_directories("${ONNXRUNTIME_ROOTDIR}/include")
link_directories("${ONNXRUNTIME_ROOTDIR}/lib")
