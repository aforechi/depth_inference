/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file dust3r.hpp
/// @brief Declares the DUST3R backend placeholder type.
/// @details This repository currently focuses on the MAST3R backend for depth
/// inference execution. DUST3R-related integration remains intentionally
/// unavailable in this module. The placeholder keeps include paths stable and
/// documents implementation status for developers and integrators.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef DUST3R_DEPTH_INFERENCE_HPP
#define DUST3R_DEPTH_INFERENCE_HPP

namespace depth_inference {
namespace model {

/// @brief Marker type indicating DUST3R support is unavailable in this module.
/// @details This type is non-instantiable and provides documentation-only API
/// continuity for potential future backend activation.
struct Dust3rUnavailable {
  /// @brief Deleted default constructor for non-instantiable marker type.
  Dust3rUnavailable() = delete;
};

}  // namespace model
}  // namespace depth_inference

#endif  // DUST3R_DEPTH_INFERENCE_HPP
