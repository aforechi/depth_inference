/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file mast3r.hpp
/// @brief Declares the MAST3R depth-inference backend.
/// @details Wraps a MAST3R ONNX model and exposes depth estimation through the
/// common `DepthInference` interface. It configures model input/output tensor
/// dimensions and converts ONNX outputs into point-map containers. The class
/// also provides a GPU warm-up routine and explicit runtime shutdown behavior.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef MAST3R_DEPTH_INFERENCE_HPP
#define MAST3R_DEPTH_INFERENCE_HPP

// Project includes
#include "../depth_inference.hpp"
#include "../inference_session.hpp"

namespace depth_inference {
namespace model {

/// @brief Runs inference on images with the MAST3R model using ONNX Runtime.
/// @details Implements preprocessing, inference dispatch, and output parsing
/// for MAST3R point-map and confidence predictions.
class Mast3rDepthInference : public DepthInference {
public:
  /// Shared pointer of type Mast3rDepthInference.
  using shared_ptr = std::shared_ptr<Mast3rDepthInference>;

  /// Size required for the longer edge of the input image.
  static constexpr int _longEdgeSize = 512;
  /// Size required for the shorter edge of the input image.
  static constexpr int _smallEdgeSize = 384;
  /// Number of channels in the input image.
  static constexpr int _channelsSize = 3;

  /// @brief Creates a shared instance of `Mast3rDepthInference`.
  /// @param pathToModel_ path to the ONNX model file.
  /// @param cudaDeviceId_ CUDA device identifier.
  /// @return Shared pointer to the created backend.
  static Mast3rDepthInference::shared_ptr make_shared(
      const std::string& pathToModel_,
      const int cudaDeviceId_ = 0) {
    return std::make_shared<Mast3rDepthInference>(pathToModel_, cudaDeviceId_);
  }

  /// @brief Constructs a new Mast3rDepthInference object.
  /// This function creates a ONNX environment and session, including loading
  /// a ONNX model to run inference on.
  /// @param pathToModel_ path to the ONNX model file.
  /// @param cudaDeviceId_ CUDA device identifier.
  /// @param warmUp_ whether to warm up the GPU.
  Mast3rDepthInference(
      const std::string& pathToModel_,
      const int cudaDeviceId_ = 0,
      const bool warmUp_ = true);

  /// @brief Runs depth inference.
  /// @param images_ input: vector of images in interleaved BGR uint8 format.
  /// @param output_ output: struct where results are saved.
  void estimate_depth(
      const std::vector<Image>& images_,
      DepthInferenceOutput& output_) override;

  /// Runs depth inference once with dummy images.
  /// This improves efficiency of later inference tasks since this will
  /// load the ONNX model and weights and warm up the GPU.
  void warm_up_gpu() override;

  /// Releases ONNXRuntime resources early (use before shutdown).
  void shutdown() override;

private:
  /// @brief Retrieves the pointmap from the outputs of
  /// Mast3r inference.
  /// @param tensorPointmap_ ONNX model output tensor with Mast3r pointmap
  /// confidence values.
  /// @param output_ output struct where results are saved.
  void __retrieve_pointmap(
      Ort::Value& tensorPointmap_,
      DepthInferenceOutput& output_);

  /// @brief Retrieves the pointmap confidences from the output of
  /// Mast3r inference.
  /// @param tensorConfidences_ ONNX model output tensor with Mast3r pointmap
  /// confidence values.
  /// @param output_ output struct where results are saved.
  void __retrieve_pointmap_confidences(
      Ort::Value& tensorConfidences_,
      DepthInferenceOutput& output_);

  /// ONNXRuntime inference session
  InferenceSession::shared_ptr _inferenceSession;

  /// Mean value to apply to each image channel when normalizing it.
  static constexpr std::array<double, 3> _normalizeMean = {0.5, 0.5, 0.5};
  /// Std dev value to apply to each image channel when normalizing it.
  static constexpr std::array<double, 3> _normalizeStdDev = {0.5, 0.5, 0.5};
};

}  // namespace model
}  // namespace depth_inference

#endif  // MAST3R_DEPTH_INFERENCE_HPP
