/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file inference_session.cpp
/// @brief Implements ONNX Runtime session lifecycle and model execution.
/// @details Configures execution providers and session options for depth-model
/// inference. It collects input/output tensor metadata from loaded models and
/// validates tensor sizes before execution. The implementation also exposes a
/// non-throwing shutdown path for safe resource release.
/// @author Valter Piedade
/// @author Pedro Miraldo

// Standard C++ libraries
#include <algorithm>
#include <iostream>

// Project includes
#include <inference_session.hpp>

namespace depth_inference {

// ---------------------------------------------------------------------------
// Construct Inference Session
// ---------------------------------------------------------------------------
InferenceSession::InferenceSession(
    const std::string pathToModel_,
    const std::string environmentName_,
    const bool useCuda_,
    const int cudaDeviceId_)
    : _cudaDeviceId(cudaDeviceId_) {

  // Create ONNX environment
  _ortEnvironment = std::make_unique<Ort::Env>(
      OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
      environmentName_.c_str());

  // environment options
  _sessionOptions = std::make_unique<Ort::SessionOptions>();
  _sessionOptions->SetGraphOptimizationLevel(
      GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
  _sessionOptions->SetInterOpNumThreads(1);

  // if requested, enable cuda for inference
  // exit fail with message if cuda is desired but the cuda ORT provider
  // is not found
  if (useCuda_) {
    std::vector<std::string> availableProviders = Ort::GetAvailableProviders();
    auto findCudaProvider = std::find(
        availableProviders.begin(),
        availableProviders.end(),
        "CUDAExecutionProvider");
    if (findCudaProvider != availableProviders.end()) {
      std::ignore = OrtSessionOptionsAppendExecutionProvider_CUDA(
          *_sessionOptions,
          _cudaDeviceId);
      std::cout << "[vpl::inference::InferenceSession]"
                   " Inference model on GPU device " +
                       std::to_string(_cudaDeviceId) + '!'
                << std::endl;
    } else {
      throw std::runtime_error(
          "[vpl::inference::InferenceSession]"
          "Cuda provider in ORT not found. Check if ORT was built with GPU!");
    }
  } else {
    std::cout << "[vpl::inference::InferenceSession]"
                 " Inference model on CPU!"
              << std::endl;
  }

  // Create ONNX session
  _ortSession = std::make_unique<Ort::Session>(
      *_ortEnvironment,
      pathToModel_.c_str(),
      *_sessionOptions);

  // Save session input/output settings as class attributes
  __save_model_settings();
  return;
}

// ---------------------------------------------------------------------------
// Save Model Tensor Metadata
// ---------------------------------------------------------------------------
void InferenceSession::__save_model_settings() {

  Ort::AllocatorWithDefaultOptions allocator;

  // Save number of input and output tensors
  _numberInputTensors = _ortSession->GetInputCount();
  _numberOutputTensors = _ortSession->GetOutputCount();

  // For each input tensor, save name
  for (size_t i = 0; i < _numberInputTensors; i++) {
    auto inputNodeName = _ortSession->GetInputNameAllocated(i, allocator);
    Ort::AllocatedStringPtr allocatedName = std::move(inputNodeName);
    std::string inputName = allocatedName.get();
    _inputTensorsNames.push_back(inputName);
  }

  // For each output tensor, save name
  for (size_t i = 0; i < _numberOutputTensors; i++) {
    auto outputNodeName = _ortSession->GetOutputNameAllocated(i, allocator);
    _ortSession->GetOutputNameAllocated(i, allocator);
    Ort::AllocatedStringPtr allocatedName = std::move(outputNodeName);
    std::string outputName = allocatedName.get();
    _outputTensorsNames.push_back(outputName);
  }
  return;
}

// ---------------------------------------------------------------------------
// Run Model Inference
// ---------------------------------------------------------------------------
std::vector<Ort::Value> InferenceSession::__run_model(
    const std::vector<std::vector<float>>& inputs_) const {

  if (_numberInputTensors != inputs_.size())
    throw std::runtime_error(
        "Invalid number of inputs: got " + std::to_string(inputs_.size()) +
        " when " + std::to_string(_numberInputTensors) + " are required!");

  // ORT values for the input and output tensors
  std::vector<Ort::Value> inputTensors;
  std::vector<Ort::Value> outputTensors;

  // Variables to save the input/output tensor names as const char *
  std::vector<const char*> inputNames;
  std::vector<const char*> outputNames;

  Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(
      OrtAllocatorType::OrtArenaAllocator,
      OrtMemType::OrtMemTypeDefault);

  // Allocate input tensors
  for (size_t i = 0; i < _numberInputTensors; i++) {
    // Save input name as const char *
    inputNames.push_back(_inputTensorsNames[i].c_str());
    const std::size_t expectedInputSize =
        static_cast<std::size_t>(__vector_product(_inputTensorsDimensions[i]));
    if (inputs_[i].size() != expectedInputSize) {
      throw std::runtime_error(
          "Invalid size for input tensor " + std::to_string(i) + ": got " +
          std::to_string(inputs_[i].size()) + " values when " +
          std::to_string(expectedInputSize) + " are required");
    }
    // Allocate Ort::Value input tensor
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        const_cast<float*>(inputs_[i].data()),
        inputs_[i].size(),
        _inputTensorsDimensions[i].data(),
        _inputTensorsDimensions[i].size());
    inputTensors.push_back(std::move(tensor));
  }

  // Allocate memory to save output tensors
  for (size_t i = 0; i < _numberOutputTensors; i++) {
    // Save output name as const char *
    outputNames.push_back(_outputTensorsNames[i].c_str());
    // Allocate Ort::Value output tensor
    const size_t outputTensorSize =
        __vector_product(_outputTensorsDimensions[i]);
    std::vector<float> outputTensorValues(outputTensorSize);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        outputTensorValues.data(),
        outputTensorSize,
        _outputTensorsDimensions[i].data(),
        _outputTensorsDimensions[i].size());
    outputTensors.push_back(std::move(tensor));
  }

  // Run inference
  outputTensors = _ortSession->Run(
      Ort::RunOptions{nullptr},
      inputNames.data(),
      inputTensors.data(),
      _numberInputTensors,
      outputNames.data(),
      _numberOutputTensors);

  return outputTensors;
}

// ---------------------------------------------------------------------------
// Destroy Inference Session
// ---------------------------------------------------------------------------
InferenceSession::~InferenceSession() noexcept {
  this->shutdown();
}

// ---------------------------------------------------------------------------
// Shutdown Inference Session
// ---------------------------------------------------------------------------
void InferenceSession::shutdown() noexcept {
  try {
    _ortSession.reset();
    _sessionOptions.reset();
    _ortEnvironment.reset();
  } catch (const Ort::Exception& e) {
    std::cerr << "[vpl::inference::InferenceSession] Shutdown ignored: "
              << e.what() << std::endl;
  } catch (...) {
    // Destructors must not throw.
  }
}

}  // namespace depth_inference
