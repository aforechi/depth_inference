/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file image_utils.cpp
/// @brief Implements image preprocessing utilities for depth inference.
/// @details Provides resizing, channel reordering, and padding operations on
/// interleaved image buffers. It converts image data into normalized CHW
/// tensors expected by ONNX models. The implementation validates dimensions and
/// channels to fail fast on malformed input buffers.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <image_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace depth_inference {
namespace image_utils {

// ---------------------------------------------------------------------------
// Resize Image
// ---------------------------------------------------------------------------
std::array<double, 2> resize_image(
    const Image& image_,
    Image& resizedImage_,
    const int longEdgeSize_,
    const bool keepAspectRatio_) {

  if (image_.empty())
    throw std::invalid_argument("resize_image: input image cannot be empty");
  if (longEdgeSize_ <= 0)
    throw std::invalid_argument("resize_image: longEdgeSize must be > 0");

  const int inputWidth = image_._width;
  const int inputHeight = image_._height;
  const int channels = image_._channels;

  double resizeFactorX, resizeFactorY;
  int outputWidth, outputHeight;
  if (keepAspectRatio_) {
    resizeFactorX = (inputWidth >= inputHeight)
                        ? longEdgeSize_ / static_cast<double>(inputWidth)
                        : longEdgeSize_ / static_cast<double>(inputHeight);
    resizeFactorY = resizeFactorX;
    outputWidth =
        std::max(1, static_cast<int>(std::lround(inputWidth * resizeFactorX)));
    outputHeight =
        std::max(1, static_cast<int>(std::lround(inputHeight * resizeFactorY)));
  } else {
    outputWidth = longEdgeSize_;
    outputHeight = longEdgeSize_;
    resizeFactorX = outputWidth / static_cast<double>(inputWidth);
    resizeFactorY = outputHeight / static_cast<double>(inputHeight);
  }

  resizedImage_._width = outputWidth;
  resizedImage_._height = outputHeight;
  resizedImage_._channels = channels;
  resizedImage_._data.assign(
      static_cast<std::size_t>(outputWidth) * outputHeight * channels,
      0U);

  const double inputXScale = static_cast<double>(inputWidth) / outputWidth;
  const double inputYScale = static_cast<double>(inputHeight) / outputHeight;

  for (int outY = 0; outY < outputHeight; ++outY) {
    const double srcY = (static_cast<double>(outY) + 0.5) * inputYScale - 0.5;
    const int y0 =
        std::clamp(static_cast<int>(std::floor(srcY)), 0, inputHeight - 1);
    const int y1 = std::clamp(y0 + 1, 0, inputHeight - 1);
    const double wy = srcY - static_cast<double>(y0);

    for (int outX = 0; outX < outputWidth; ++outX) {
      const double srcX = (static_cast<double>(outX) + 0.5) * inputXScale - 0.5;
      const int x0 =
          std::clamp(static_cast<int>(std::floor(srcX)), 0, inputWidth - 1);
      const int x1 = std::clamp(x0 + 1, 0, inputWidth - 1);
      const double wx = srcX - static_cast<double>(x0);

      const std::size_t outBase =
          (static_cast<std::size_t>(outY) * outputWidth + outX) * channels;
      const std::size_t base00 =
          (static_cast<std::size_t>(y0) * inputWidth + x0) * channels;
      const std::size_t base01 =
          (static_cast<std::size_t>(y0) * inputWidth + x1) * channels;
      const std::size_t base10 =
          (static_cast<std::size_t>(y1) * inputWidth + x0) * channels;
      const std::size_t base11 =
          (static_cast<std::size_t>(y1) * inputWidth + x1) * channels;

      for (int c = 0; c < channels; ++c) {
        const double v00 = static_cast<double>(image_._data[base00 + c]);
        const double v01 = static_cast<double>(image_._data[base01 + c]);
        const double v10 = static_cast<double>(image_._data[base10 + c]);
        const double v11 = static_cast<double>(image_._data[base11 + c]);
        const double value = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
                             wy * ((1.0 - wx) * v10 + wx * v11);
        resizedImage_._data[outBase + c] =
            static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
      }
    }
  }

  return {resizeFactorX, resizeFactorY};
}

// ---------------------------------------------------------------------------
// Convert BGR to RGB
// ---------------------------------------------------------------------------
void bgr_to_rgb(Image& image_) {
  if (image_.empty())
    throw std::invalid_argument("bgr_to_rgb: input image cannot be empty");
  if (image_._channels != 3)
    throw std::invalid_argument("bgr_to_rgb: expected 3-channel image");

  const std::size_t pixelCount =
      static_cast<std::size_t>(image_._width) * image_._height;
  for (std::size_t i = 0; i < pixelCount; ++i) {
    const std::size_t base = i * 3;
    std::swap(image_._data[base + 0], image_._data[base + 2]);
  }
  return;
}

// ---------------------------------------------------------------------------
// Pad Image
// ---------------------------------------------------------------------------
void pad_image(
    Image& image_,
    const int expectedHeight_,
    const int expectedWidth_,
    const std::uint8_t padValue_) {
  if (image_.empty())
    throw std::invalid_argument("pad_image: input image cannot be empty");
  if (expectedHeight_ <= 0 || expectedWidth_ <= 0)
    throw std::invalid_argument("pad_image: expected dimensions must be > 0");
  if (expectedHeight_ < image_._height || expectedWidth_ < image_._width)
    throw std::invalid_argument(
        "pad_image: expected dimensions must be >= input dimensions");

  if (expectedHeight_ == image_._height && expectedWidth_ == image_._width)
    return;

  Image padded;
  padded._width = expectedWidth_;
  padded._height = expectedHeight_;
  padded._channels = image_._channels;
  padded._data.assign(
      static_cast<std::size_t>(expectedWidth_) * expectedHeight_ *
          padded._channels,
      padValue_);

  const std::size_t inputRowBytes =
      static_cast<std::size_t>(image_._width) * image_._channels;
  const std::size_t outputRowBytes =
      static_cast<std::size_t>(padded._width) * padded._channels;
  for (int row = 0; row < image_._height; ++row) {
    const std::size_t inputOffset =
        static_cast<std::size_t>(row) * inputRowBytes;
    const std::size_t outputOffset =
        static_cast<std::size_t>(row) * outputRowBytes;
    std::memcpy(
        padded._data.data() + outputOffset,
        image_._data.data() + inputOffset,
        inputRowBytes);
  }

  image_ = std::move(padded);
}

// ---------------------------------------------------------------------------
// Create CHW Tensor
// ---------------------------------------------------------------------------
std::vector<float> create_4dim_tensor(
    const Image& image_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_) {
  if (image_.empty())
    throw std::invalid_argument(
        "create_4dim_tensor: input image cannot be empty");
  if (image_._channels != 3)
    throw std::invalid_argument("create_4dim_tensor: expected 3-channel image");

  const int height = image_._height;
  const int width = image_._width;
  const int channels = image_._channels;
  const std::size_t planeSize = static_cast<std::size_t>(height) * width;
  std::vector<float> tensor(planeSize * channels, 0.0f);

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t pixelBase =
          (static_cast<std::size_t>(y) * width + x) * channels;
      const std::size_t planarOffset = static_cast<std::size_t>(y) * width + x;

      for (int c = 0; c < channels; ++c) {
        const float normalized =
            static_cast<float>(image_._data[pixelBase + c]) / 255.0f;
        tensor[static_cast<std::size_t>(c) * planeSize + planarOffset] =
            (normalized - static_cast<float>(normalizeMean_[c])) /
            static_cast<float>(normalizeStdDev_[c]);
      }
    }
  }

  return tensor;
}

// ---------------------------------------------------------------------------
// Preprocess Image to Tensor
// ---------------------------------------------------------------------------
std::vector<float> image_to_tensor(
    const Image& image_,
    const int longEdgeSize_,
    const int expectedHeight_,
    const int expectedWidth_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_) {
  if (image_._channels != 3)
    throw std::runtime_error("Invalid input image: expected 3 channels (RGB)");

  Image preprocessedImage = image_;

  // Resize by long edge while preserving aspect ratio
  const int longEdge = std::max(image_._width, image_._height);
  if (longEdge != longEdgeSize_) {
    Image resizedImage;
    resize_image(preprocessedImage, resizedImage, longEdgeSize_);
    preprocessedImage = std::move(resizedImage);
  }

  // Pad to ONNX expected size
  pad_image(preprocessedImage, expectedHeight_, expectedWidth_);

  // Convert BGR to RGB
  // bgr_to_rgb(preprocessedImage);

  // Convert to normalized CHW float tensor
  return create_4dim_tensor(
      preprocessedImage,
      normalizeMean_,
      normalizeStdDev_);
}

}  // namespace image_utils
}  // namespace depth_inference
