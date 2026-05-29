/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file depth_inference.hpp
/// @brief Declares the public API for monocular depth inference.
/// @details Defines image and output containers used by callers and model
/// backends. It provides point-map and confidence-map access helpers with
/// bounds checks. The interface exposes a factory for backend creation and
/// lifecycle hooks for inference execution. These abstractions are consumed by
/// applications that run MAST3R depth estimation.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef DEPTH_INFERENCE_HPP
#define DEPTH_INFERENCE_HPP

// Standard library includes
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace depth_inference {

/// Method for depth inference.
enum DepthInferenceMethod {
  /// MAST3R: Grounding Image Matching in 3D with MASt3R.
  MAST3R,
};

/// @brief Raw image container in interleaved HWC layout.
/// Data type is 8-bit unsigned integer, with channels in BGR order.
struct Image {
  /// Image width in pixels.
  int _width = 0;
  /// Image height in pixels.
  int _height = 0;
  /// Number of channels in the image (should be 3 for BGR).
  int _channels = 0;
  /// Image data in interleaved HWC layout (BGR order).
  std::vector<std::uint8_t> _data;

  /// @brief Default constructor for an empty image.
  Image() = default;

  /// @brief Constructs an Image with the given dimensions and data.
  /// @param imageWidth_ Width of the image in pixels.
  /// @param imageHeight_ Height of the image in pixels.
  /// @param imageChannels_ Number of channels in the image (should be 3 for BGR).
  /// @param imageData_ Image data in interleaved HWC layout (BGR order).
  Image(
      const int imageWidth_,
      const int imageHeight_,
      const int imageChannels_,
      std::vector<std::uint8_t> imageData_)
      : _width(imageWidth_),
        _height(imageHeight_),
        _channels(imageChannels_),
        _data(std::move(imageData_)) {
    const std::size_t expectedSize = static_cast<std::size_t>(_width) *
                                     static_cast<std::size_t>(_height) *
                                     static_cast<std::size_t>(_channels);
    if (_width <= 0 || _height <= 0 || _channels <= 0)
      throw std::invalid_argument("Image dimensions/channels must be > 0");
    if (_data.size() != expectedSize)
      throw std::invalid_argument(
          "Image data size does not match width*height*channels");
  }

  /// @brief Checks if the image is empty (i.e., has no data).
  /// @return true if the image is empty, false otherwise.
  bool empty() const { return _data.empty(); }
};

/// @brief Point-map data for a single output image.
/// @details Stores dense XYZ values in row-major order and keeps a lightweight
/// span view used by constant accessors.
struct PointMap {
  /// Typedef to std::unique_ptr of PointMap.
  typedef std::unique_ptr<PointMap> unique_ptr;
  /// Typedef to std::shared_ptr of PointMap.
  typedef std::shared_ptr<PointMap> shared_ptr;

  /// @brief Static method to create a unique_ptr of PointMap.
  /// @param dataIn_ vector of point map values.
  /// @param dims_ dimensions of the point map [height, width, channels].
  /// @return Unique pointer owning a new point-map instance.
  static unique_ptr make_unique(
      std::vector<float> dataIn_,
      std::array<int, 3> dims_) {
    return std::make_unique<PointMap>(dataIn_, dims_);
  }
  /// @brief Static method to create a unique_ptr of PointMap.
  /// @param other_ another PointMap to copy from.
  /// @return Unique pointer owning a copy of `other_`.
  static unique_ptr make_unique(const PointMap& other_) {
    return std::make_unique<PointMap>(other_);
  }
  /// @brief Static method to create a shared_ptr of PointMap.
  /// @param dataIn_ vector of point map values.
  /// @param dims_ dimensions of the point map [height, width, channels].
  /// @return Shared pointer to a new point-map instance.
  static shared_ptr make_shared(
      std::vector<float> dataIn_,
      std::array<int, 3> dims_) {
    return std::make_shared<PointMap>(dataIn_, dims_);
  }
  /// @brief Static method to create a shared_ptr of PointMap.
  /// @param other_ another PointMap to copy from.
  /// @return Shared pointer to a copy of `other_`.
  static shared_ptr make_shared(const PointMap& other_) {
    return std::make_shared<PointMap>(other_);
  }

  /// @brief Constructor for PointMap.
  /// @param dataIn_ vector of point map values.
  /// @param dims_ dimensions of the point map [height, width, channels].
  PointMap(std::vector<float> dataIn_, std::array<int, 3> dims_)
      : _data(dataIn_),
        _dataView(_data.data(), _data.size()),
        _dimensions(dims_) {}

  /// @brief Copy constructor for PointMap.
  /// @param other_ another PointMap to copy from.
  PointMap(const PointMap& other_)
      : _data(other_._data),
        _dataView(_data.data(), _data.size()),
        _dimensions(other_._dimensions) {}

  /// @brief Get point map value for a given row and column.
  /// @param row_ row index.
  /// @param col_ column index.
  /// @return XYZ value at `(row_, col_)`.
  const std::array<float, 3> operator()(const int& row_, const int& col_) const;

  /// @brief Check if the point map is empty.
  /// @return true if the point map is empty, false otherwise.
  inline bool empty() const { return _data.empty(); }

  /// @brief Scale the point map values by a given factor.
  /// @param factor_ scaling factor.
  inline void scale(float factor_) {
    for (auto& value : _data)
      value *= factor_;
  }

  /// Data of the point map.
  std::vector<float> _data;
  /// View into the point map data.
  std::span<const float> _dataView;
  /// Dimensions of the point maps [height, width, channels].
  std::array<int, 3> _dimensions;
};

/// @brief Confidence-map data for a single output image.
/// @details Stores one confidence value per pixel and offers bounds-checked
/// access through an index operator.
struct PointConfidenceMap {
  /// Typedef to std::unique_ptr of PointConfidenceMap.
  typedef std::unique_ptr<PointConfidenceMap> unique_ptr;
  /// Typedef to std::shared_ptr of PointConfidenceMap.
  typedef std::shared_ptr<PointConfidenceMap> shared_ptr;

  /// @brief Static method to create a unique_ptr of PointConfidenceMap.
  /// @param dataIn_ vector of confidence values.
  /// @param dims_ dimensions of the confidence map [height, width].
  /// @return Unique pointer owning a new confidence-map.
  static unique_ptr make_unique(
      std::vector<float> dataIn_,
      std::array<int, 2> dims_) {
    return std::make_unique<PointConfidenceMap>(dataIn_, dims_);
  }

  /// @brief Static method to create a unique_ptr of PointConfidenceMap.
  /// @param other_ another PointConfidenceMap to copy from.
  /// @return Unique pointer owning a copy of `other_`.
  static unique_ptr make_unique(const PointConfidenceMap& other_) {
    return std::make_unique<PointConfidenceMap>(other_);
  }

  /// @brief Static method to create a shared_ptr of PointConfidenceMap.
  /// @param dataIn_ vector of confidence values.
  /// @param dims_ dimensions of the confidence map [height, width].
  /// @return Shared pointer to a new confidence-map.
  static shared_ptr make_shared(
      std::vector<float> dataIn_,
      std::array<int, 2> dims_) {
    return std::make_shared<PointConfidenceMap>(dataIn_, dims_);
  }

  /// @brief Static method to create a shared_ptr of PointConfidenceMap.
  /// @param other_ another PointConfidenceMap to copy from.
  /// @return Shared pointer to a copy of `other_`.
  static shared_ptr make_shared(const PointConfidenceMap& other_) {
    return std::make_shared<PointConfidenceMap>(other_);
  }

  /// @brief Constructor for PointConfidenceMap.
  /// @param dataIn_ vector of confidence values.
  /// @param dims_ dimensions of the confidence map [height, width].
  PointConfidenceMap(std::vector<float> dataIn_, std::array<int, 2> dims_)
      : _data(dataIn_),
        _dataView(_data.data(), _data.size()),
        _dimensions(dims_) {}

  /// @brief Copy constructor for PointConfidenceMap.
  /// @param other_ another PointConfidenceMap to copy from.
  PointConfidenceMap(const PointConfidenceMap& other_)
      : _data(other_._data),
        _dataView(_data.data(), _data.size()),
        _dimensions(other_._dimensions) {}

  /// @brief Get confidence value for a given row and column.
  /// @param row_ row index.
  /// @param col_ column index.
  /// @return Confidence value at `(row_, col_)`.
  const float operator()(const int& row_, const int& col_) const;

  /// @brief Check if the confidence map is empty.
  /// @return true if the confidence map is empty, false otherwise.
  inline bool empty() const { return _data.empty(); }

  /// Data of the confidence map
  std::vector<float> _data;
  /// View into the confidence map data
  std::span<const float> _dataView;
  /// Dimensions of the confidence map [height, width].
  std::array<int, 2> _dimensions;
};

/// @brief Container for depth-inference outputs.
/// @details Holds one point-map and one confidence-map per produced output.
struct DepthInferenceOutput {
  /// @brief Gets point-map and confidence-map for a given output index.
  /// @param idx_ output index.
  /// @return Output pair at `idx_`.
  std::pair<PointMap, PointConfidenceMap> operator[](std::size_t idx_) const {
    if (idx_ >= _pointmap.size())
      throw std::out_of_range("pointmap: idx out of range");
    if (idx_ >= _pointmapConfidence.size())
      throw std::out_of_range("pointmapConfidence: idx out of range");
    return {_pointmap[idx_], _pointmapConfidence[idx_]};
  }

  /// @brief Gets number of outputs (point-map entries).
  /// @return Number of outputs in this container.
  std::size_t number_output() const { return _pointmap.size(); }

  /// Vector of point maps (one per input image)
  std::vector<PointMap> _pointmap;
  /// Vector of confidence maps (one per input image)
  std::vector<PointConfidenceMap> _pointmapConfidence;
};

/// @brief Abstract base class for depth-inference backends.
/// @details Defines the common factory and runtime lifecycle used by concrete
/// depth models. Implementations convert one or more images into point-maps and
/// confidence-maps. They may optionally warm up runtime resources for latency
/// stability and expose explicit shutdown control.
class DepthInference {
public:
  /// @brief Configuration structure for `DepthInference` creation.
  struct Config {
    /// @brief Depth-inference backend to instantiate.
    DepthInferenceMethod _method;
    /// @brief Optional assets directory override (absolute or relative path).
    /// When empty, the library uses its compiled-in default assets path.
    std::string _assets_dir;
    /// @brief CUDA device identifier used by ONNX Runtime.
    int _cudaDeviceId = 0;
  };

  /// Typedef to a std::unique_ptr of type DepthInference
  using unique_ptr = std::unique_ptr<DepthInference>;
  /// Typedef to a std::shared_ptr of type DepthInference
  using shared_ptr = std::shared_ptr<DepthInference>;
  /// Typedef to a std::weak_ptr of type DepthInference
  using weak_ptr = std::weak_ptr<DepthInference>;

  /// @brief Destructor for DepthInference
  virtual ~DepthInference() = default;

  /// @brief Creates a depth-inference backend from runtime configuration.
  /// @param config_ configuration for depth backend construction.
  /// @return Shared pointer to the created backend.
  static DepthInference::shared_ptr create(const Config& config_);

  /// @brief Runs depth inference.
  /// @param images_ input: vector of images (minimum 1, maximum 4)
  /// @param output_ output: struct where results are saved
  virtual void estimate_depth(
      const std::vector<Image>& images_,
      DepthInferenceOutput& output_) = 0;

  /// @brief Runs depth inference once with dummy images.
  /// This improves efficiency of later inference tasks since this will
  /// load the ONNX model and weights and warm up the GPU.
  virtual void warm_up_gpu() = 0;

  /// @brief Releases ONNXRuntime resources early (use before shutdown).
  virtual void shutdown() = 0;
};

}  // namespace depth_inference

#endif  // DEPTH_INFERENCE_HPP
