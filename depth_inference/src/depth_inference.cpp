/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file depth_inference.cpp
/// @brief Implements depth-inference factory and output access helpers.
/// @details Resolves runtime configuration into concrete depth backend
/// instances. It provides bounds-checked accessors for point-map and
/// confidence-map containers. The implementation centralizes shared value-view
/// logic used by downstream depth consumers.
/// @author Valter Piedade
/// @author Pedro Miraldo

// Standard library includes
#include <stdexcept>

// Project includes
#include <depth_inference.hpp>
#include <models/mast3r.hpp>

namespace depth_inference {

// ---------------------------------------------------------------------------
// Create Depth-Inference Backend
// ---------------------------------------------------------------------------
DepthInference::shared_ptr DepthInference::create(
    const DepthInference::Config& config_) {

  // Get path to ONNX model for the specified depth inference method
  // default path is the compiled-in assets path, but it can be overridden by
  // the user via config._assets_dir
  const std::string assets_root = !config_._assets_dir.empty()
                                      ? config_._assets_dir
#ifdef DEPTH_INFERENCE_ASSETS_DIR
                                      : std::string(DEPTH_INFERENCE_ASSETS_DIR)
#else
                                      : std::string("assets")
#endif
      ;

  // Create and return depth inference object for the specified method
  if (config_._method == DepthInferenceMethod::MAST3R)
    return std::static_pointer_cast<DepthInference>(
        model::Mast3rDepthInference::make_shared(
            assets_root + "/mast3r_onnx_model/mast3r.onnx",
            config_._cudaDeviceId));
  else
    throw std::invalid_argument("Invalid depth inference method");
}

// ---------------------------------------------------------------------------
// Point-Map Value Access
// ---------------------------------------------------------------------------
const std::array<float, 3> PointMap::operator()(
    const int& row_,
    const int& col_) const {

  const int& height = _dimensions[0];
  const int& width = _dimensions[1];
  const int& channels = _dimensions[2];
  if (row_ < 0 || col_ < 0 || row_ >= height || col_ >= width)
    throw std::out_of_range("PointMap::operator: index out of range");

  const std::size_t idx =
      (static_cast<std::size_t>(row_) * static_cast<std::size_t>(width) +
       static_cast<std::size_t>(col_)) *
      channels;

  const std::size_t idx1 = idx + 0;  // channel 0
  const std::size_t idx2 = idx + 1;  // channel 1
  const std::size_t idx3 = idx + 2;  // channel 2
  return {_dataView[idx1], _dataView[idx2], _dataView[idx3]};
}

// ---------------------------------------------------------------------------
// Confidence-Map Value Access
// ---------------------------------------------------------------------------
const float PointConfidenceMap::operator()(const int& row_, const int& col_)
    const {

  const int& height = _dimensions[0];
  const int& width = _dimensions[1];
  if (row_ < 0 || col_ < 0 || row_ >= height || col_ >= width)
    throw std::out_of_range("PointConfidenceMap::operator: index out of range");

  const std::size_t idx =
      (static_cast<std::size_t>(row_) * static_cast<std::size_t>(width) +
       static_cast<std::size_t>(col_));
  return _dataView[idx];
}

}  // namespace depth_inference
