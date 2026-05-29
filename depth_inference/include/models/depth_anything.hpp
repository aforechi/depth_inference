/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file depth_anything.hpp
/// @brief Declares the Depth Anything V2 backend placeholder type.
/// @details This repository currently ships the MAST3R backend as the active
/// implementation. The Depth Anything V2 integration points are intentionally
/// represented as an unavailable marker in this module. This header preserves a
/// stable include path for downstream code while clearly documenting status.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef DEPTH_ANYTHING_DEPTH_INFERENCE_HPP
#define DEPTH_ANYTHING_DEPTH_INFERENCE_HPP

namespace depth_inference {
namespace model {

/// @brief Marker type indicating Depth Anything V2 is not implemented here.
/// @details This type is non-instantiable and exists only to document backend
/// availability in the current library build.
struct DepthAnythingV2Unavailable {
  /// @brief Deleted default constructor for non-instantiable marker type.
  DepthAnythingV2Unavailable() = delete;
};

}  // namespace model
}  // namespace depth_inference

#endif  // DEPTH_ANYTHING_DEPTH_INFERENCE_HPP
