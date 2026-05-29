/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file mast3r.cpp
/// @brief Implements the MAST3R depth-inference backend.
/// @details Initializes ONNX Runtime resources and configures tensor shapes for
/// MAST3R execution. It preprocesses image inputs, executes the ONNX model, and
/// converts outputs into point-map and confidence-map containers. The backend
/// also supports warm-up and explicit release of runtime resources.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <image_utils.hpp>
#include <models/mast3r.hpp>

#include <limits>
#include <utility>

namespace depth_inference {
namespace model {

// ---------------------------------------------------------------------------
// Construct MAST3R Backend
// ---------------------------------------------------------------------------
Mast3rDepthInference::Mast3rDepthInference(
    const std::string& pathToModel_,
    const int cudaDeviceId_,
    const bool warmUp_) {

  // initialize inference session
  const std::string environmentName = "mast3r-inference";
  const bool useCuda = true;
  _inferenceSession = InferenceSession::make_shared(
      pathToModel_,
      environmentName,
      useCuda,
      cudaDeviceId_);

  const int longEdgeSize = Mast3rDepthInference::_longEdgeSize;
  const int smallEdgeSize = Mast3rDepthInference::_smallEdgeSize;
  const int channelsSize = Mast3rDepthInference::_channelsSize;

  // Set input tensor sizes
  _inferenceSession->__set_input_tensors_dimensions(
      {{1, channelsSize, smallEdgeSize, longEdgeSize},
       {1, channelsSize, smallEdgeSize, longEdgeSize}});
  // Set output tensor sizes
  _inferenceSession->__set_output_tensors_dimensions(
      {{1, smallEdgeSize, longEdgeSize, channelsSize},
       {1, smallEdgeSize, longEdgeSize},
       {1, smallEdgeSize, longEdgeSize, 24},
       {1, smallEdgeSize, longEdgeSize},
       {1, smallEdgeSize, longEdgeSize},
       {1, smallEdgeSize, longEdgeSize, 24},
       {1, smallEdgeSize, longEdgeSize},
       {1, smallEdgeSize, longEdgeSize, channelsSize}});

  // Warm up GPU by running inference once with dummy images
  if (warmUp_) this->warm_up_gpu();
}

// ---------------------------------------------------------------------------
// Estimate Depth
// ---------------------------------------------------------------------------
void Mast3rDepthInference::estimate_depth(
    const std::vector<Image>& images_,
    DepthInferenceOutput& output_) {

  // Check that the number of input images is valid (1 or 2)
  if (images_.size() < 1)
    throw std::runtime_error(
        "Invalid number of input images: got " +
        std::to_string(images_.size()) + " when at least 1 is required!");

  // Pre-process input images
  std::vector<float> input1, input2;
  if (images_.size() == 1) {
    input1 = image_utils::image_to_tensor(
        images_[0],
        _longEdgeSize,
        Mast3rDepthInference::_smallEdgeSize,
        Mast3rDepthInference::_longEdgeSize,
        _normalizeMean,
        _normalizeStdDev);
    input2 = input1;
  } else {
    input1 = image_utils::image_to_tensor(
        images_[0],
        _longEdgeSize,
        Mast3rDepthInference::_smallEdgeSize,
        Mast3rDepthInference::_longEdgeSize,
        _normalizeMean,
        _normalizeStdDev);
    input2 = image_utils::image_to_tensor(
        images_[1],
        _longEdgeSize,
        Mast3rDepthInference::_smallEdgeSize,
        Mast3rDepthInference::_longEdgeSize,
        _normalizeMean,
        _normalizeStdDev);
  }

  // Run inference
  std::vector<std::vector<float>> onnxInput = {
      std::move(input1),
      std::move(input2)};
  std::vector<Ort::Value> onnxOutput =
      _inferenceSession->__run_model(onnxInput);

  // Output order:
  // [0] -> pointmap from input 1: size [1 x H x W x C], C=3
  // [1] -> pointmap confidences from input 1: size [1 x H x W]
  // [2] -> descriptors from input 1: size [1 x H x W x 24]
  // [3] -> descriptor confidences from input 1: size [1 x H x W]
  // [4] -> pointmap confidences from input 2: size [1 x H x W]
  // [5] -> descriptors from input 2: size [1 x H x W x 24]
  // [6] -> descriptor confidences from input 2: size [1 x H x W]
  // [7] -> pointmap from input 2: size [1 x H x W x C], C=3

  // Process output pointmap from input 1
  __retrieve_pointmap(onnxOutput[0], output_);
  __retrieve_pointmap_confidences(onnxOutput[1], output_);

  // Process output pointmap from input 2
  // __retrieve_pointmap(onnxOutput[7], output_);
  // __retrieve_pointmap_confidences(onnxOutput[4], output_);
  return;
}

// ---------------------------------------------------------------------------
// Retrieve Point Map
// ---------------------------------------------------------------------------
void Mast3rDepthInference::__retrieve_pointmap(
    Ort::Value& tensor_,
    DepthInferenceOutput& output_) {

  // Get pointmap output data
  float* outputData = tensor_.GetTensorMutableData<float>();
  // Get dimensions of the output data
  std::vector<int64_t> dimensions =
      tensor_.GetTensorTypeAndShapeInfo().GetShape();

  // Pointmap has the format [1 x H x W x C]
  const int H = static_cast<int>(dimensions[1]);
  const int W = static_cast<int>(dimensions[2]);
  const int C = static_cast<int>(dimensions[3]);

  // Convert pointmap data to vector
  const size_t count = static_cast<size_t>(H) * W * C;
  std::vector<float> pointMapVector(outputData, outputData + count);

  // Save pointmap and dimensions in output struct
  PointMap pointmap(pointMapVector, {H, W, C});
  output_._pointmap.push_back(pointmap);
  return;
}

// ---------------------------------------------------------------------------
// Retrieve Point-Map Confidences
// ---------------------------------------------------------------------------
void Mast3rDepthInference::__retrieve_pointmap_confidences(
    Ort::Value& tensor_,
    DepthInferenceOutput& output_) {

  // Get confidences output data
  float* outputData = tensor_.GetTensorMutableData<float>();
  // Get dimensions of the output data
  std::vector<int64_t> dimensions =
      tensor_.GetTensorTypeAndShapeInfo().GetShape();

  // Pointmap confidences have the format [1 x H x W]
  const int H = static_cast<int>(dimensions[1]);
  const int W = static_cast<int>(dimensions[2]);

  // Convert confidences data to vector (normalize to [0, 1])
  const size_t count = static_cast<size_t>(H) * W;
  float minValue = std::numeric_limits<float>::infinity();
  float maxValue = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < count; ++i) {
    const float v = outputData[i];
    if (v < minValue) minValue = v;
    if (v > maxValue) maxValue = v;
  }

  std::vector<float> confidencesVector(count);
  const float range = maxValue - minValue;
  if (range > 0.0f) {
    const float invRange = 1.0f / range;
    for (size_t i = 0; i < count; ++i)
      confidencesVector[i] = (outputData[i] - minValue) * invRange;
  } else {
    for (size_t i = 0; i < count; ++i)
      confidencesVector[i] = 0.0f;
  }

  // Save confidences and dimensions in output struct
  PointConfidenceMap confidences(confidencesVector, {H, W});
  output_._pointmapConfidence.push_back(confidences);
  return;
}

// ---------------------------------------------------------------------------
// Warm Up GPU
// ---------------------------------------------------------------------------
void Mast3rDepthInference::warm_up_gpu() {
  // Create dummy image
  Image dummy;
  dummy._width = Mast3rDepthInference::_longEdgeSize;
  dummy._height = Mast3rDepthInference::_smallEdgeSize;
  dummy._channels = Mast3rDepthInference::_channelsSize;
  dummy._data.assign(
      static_cast<std::size_t>(dummy._width) * dummy._height * dummy._channels,
      0U);
  // Run inference for MAST3R
  DepthInferenceOutput output;
  this->estimate_depth({dummy}, output);
  return;
}

// ---------------------------------------------------------------------------
// Shutdown MAST3R Backend
// ---------------------------------------------------------------------------
void Mast3rDepthInference::shutdown() {
  if (_inferenceSession) {
    _inferenceSession->shutdown();
    _inferenceSession.reset();
  }
  return;
}

}  // namespace model
}  // namespace depth_inference
