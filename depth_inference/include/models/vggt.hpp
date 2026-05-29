/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file vggt.hpp
/// @brief Declares the VGGT backend placeholder type.
/// @details The current depth-inference module exposes MAST3R as the active
/// implementation path. VGGT integration is intentionally unavailable in this
/// codebase revision and is represented with an explicit marker type. This
/// keeps the include contract stable while documenting backend status.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef VGGT_DEPTH_INFERENCE_HPP
#define VGGT_DEPTH_INFERENCE_HPP

namespace depth_inference {
namespace model {

/// @brief Marker type indicating VGGT support is unavailable in this module.
/// @details This type is non-instantiable and serves as API-level
/// documentation for optional backend availability.
struct VggtUnavailable {
  /// @brief Deleted default constructor for non-instantiable marker type.
  VggtUnavailable() = delete;
};

}  // namespace model
}  // namespace depth_inference

#endif  // VGGT_DEPTH_INFERENCE_HPP
