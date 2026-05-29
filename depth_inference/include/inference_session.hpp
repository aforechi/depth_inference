/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file inference_session.hpp
/// @brief Declares the ONNX Runtime session wrapper for depth inference.
/// @details Provides lifecycle management for ONNX Runtime environment, session
/// options, and model sessions. It exposes tensor-shape configuration used by
/// model-specific wrappers before inference execution. The helper methods
/// allocate inputs and outputs and execute models with validated dimensions.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef INFERENCE_SESSION_HPP
#define INFERENCE_SESSION_HPP

// Standard C++ libraries
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

// Third-party includes
#include <onnxruntime_cxx_api.h>

namespace depth_inference {

/// @brief Base class to run inference with the ONNX Runtime C++ API.
/// @details Owns ONNX Runtime objects and implements a reusable model execution
/// path shared by depth-inference backends.
class InferenceSession {
public:
  /// Typedef to a std::shared_ptr of type InferenceSession.
  using shared_ptr = std::shared_ptr<InferenceSession>;

  /// @brief Creates a new std::shared_ptr of type InferenceSession.
  /// @param pathToModel_ path to the ONNX model file.
  /// @param environmentName_ name for the ONNX environment.
  /// @param useCuda_ Flag to set the usage of CUDA (default: True).
  /// @param cudaDeviceId_ CUDA device identifier.
  /// @return Shared pointer to a new inference session object.
  static InferenceSession::shared_ptr make_shared(
      const std::string pathToModel_,
      const std::string environmentName_,
      const bool useCuda_ = true,
      const int cudaDeviceId_ = 0) {
    return InferenceSession::shared_ptr(new InferenceSession(
        pathToModel_,
        environmentName_,
        useCuda_,
        cudaDeviceId_));
  }

  /// @brief InferenceSession object destructor.
  virtual ~InferenceSession() noexcept;

  /// @brief Explicitly releases resources in a safe order.
  void shutdown() noexcept;

  /// @brief Runs inference on the loaded ONNX model.
  /// @param inputs_ Vector of input tensors in contiguous CHW float format.
  /// @return Output tensor values produced by the ONNX model.
  std::vector<Ort::Value> __run_model(
      const std::vector<std::vector<float>>& inputs_) const;

  /// @brief Set input tensor dimensions
  /// @param inputTensorsDimensions_ Vector of dimensions for each input tensor
  void __set_input_tensors_dimensions(
      const std::vector<std::vector<int64_t>>& inputTensorsDimensions_) {
    _inputTensorsDimensions = inputTensorsDimensions_;
  }

  /// @brief Set output tensor dimensions
  /// @param outputTensorsDimensions_ Vector of dimensions for each output tensor
  void __set_output_tensors_dimensions(
      const std::vector<std::vector<int64_t>>& outputTensorsDimensions_) {
    _outputTensorsDimensions = outputTensorsDimensions_;
  }

protected:
  /// @brief Construct a new InferenceSession object.
  /// This function creates a ONNX environment and session, including loading
  /// a ONNX model to run inference on.
  /// @param pathToModel_ path to the ONNX model file.
  /// @param environmentName_ name for the ONNX environment.
  /// @param useCuda_ Flag to set the usage of CUDA (default: True).
  /// @param cudaDeviceId_ CUDA device identifier.
  InferenceSession(
      const std::string pathToModel_,
      const std::string environmentName_,
      const bool useCuda_ = true,
      const int cudaDeviceId_ = 0);

private:
  /// @brief Computes the product of all elements in a vector.
  /// @param vector_ Input vector of type int64_t.
  /// @return Product of all vector elements.
  inline int64_t __vector_product(const std::vector<int64_t>& vector_) const {
    return std::accumulate(
        vector_.begin(),
        vector_.end(),
        1,
        std::multiplies<int64_t>());
  }

  /// @brief Saves data about the ONNX model tensor inputs.
  void __save_model_settings();

  /// @brief ONNX Runtime environment object.
  std::unique_ptr<Ort::Env> _ortEnvironment;
  /// @brief ONNX Runtime session options.
  std::unique_ptr<Ort::SessionOptions> _sessionOptions;
  /// @brief ONNX Runtime model session.
  std::unique_ptr<Ort::Session> _ortSession;

  /// @brief Number of model input tensors.
  size_t _numberInputTensors;
  /// @brief Number of model output tensors.
  size_t _numberOutputTensors;
  /// @brief Names of all model input tensors.
  std::vector<std::string> _inputTensorsNames;
  /// @brief Names of all model output tensors.
  std::vector<std::string> _outputTensorsNames;
  /// @brief Dimensions for each model input tensor.
  /// Note: this is populated by derived classes.
  std::vector<std::vector<int64_t>> _inputTensorsDimensions;
  /// @brief Dimensions for each model output tensor.
  /// Note: this is populated by derived classes.
  std::vector<std::vector<int64_t>> _outputTensorsDimensions;

  /// @brief CUDA device identifier used by the execution provider.
  int _cudaDeviceId = 0;
};

}  // namespace depth_inference

#endif  // INFERENCE_SESSION_HPP
