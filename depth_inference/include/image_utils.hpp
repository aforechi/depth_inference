/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file image_utils.hpp
/// @brief Declares image preprocessing utilities for depth inference.
/// @details Provides helpers for resizing, channel conversion, padding, and
/// tensor conversion from interleaved image buffers. The routines validate
/// geometry and channel constraints before producing model-ready tensors.
/// These utilities are shared by model backends that run ONNX inference.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef IMAGE_UTILS_HPP
#define IMAGE_UTILS_HPP

#include <array>
#include <cstdint>
#include <vector>

#include <depth_inference.hpp>

namespace depth_inference {
namespace image_utils {

/// @brief Resizes the input image according to the input long edge.
/// @param image_ image to resize
/// @param resizedImage_ [input/output] resized image
/// @param longEdgeSize_ desired size for the long edge of the image
/// @param keepAspectRatio_ flag to specify if the aspect ratio should be preserved.
/// @return Resize scale factors `[sx, sy]`.
std::array<double, 2> resize_image(
    const Image& image_,
    Image& resizedImage_,
    const int longEdgeSize_,
    const bool keepAspectRatio_ = true);

/// @brief Converts a BGR image to RGB format in-place.
/// @param image_ input image
void bgr_to_rgb(Image& image_);

/// @brief Pads the image with constant values (bottom/right) to requested size.
/// @param image_ [input/output] image to be padded
/// @param expectedHeight_ requested output height
/// @param expectedWidth_ requested output width
/// @param padValue_ value used for padding
void pad_image(
    Image& image_,
    const int expectedHeight_,
    const int expectedWidth_,
    const std::uint8_t padValue_ = 0U);

/// @brief Creates a 4D tensor from image in CHW format.
/// The image is converted from uint8 [0,255] to float [0,1], then normalized.
/// @param image_ input image in RGB interleaved HWC layout
/// @param normalizeMean_ mean values per channel
/// @param normalizeStdDev_ standard deviations per channel
/// @return Tensor in CHW layout.
std::vector<float> create_4dim_tensor(
    const Image& image_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_);

/// @brief Preprocesses one image for MAST3R inference.
/// Steps:
/// 1) Validate 3 channels (BGR uint8 interleaved)
/// 2) Resize by long edge while preserving aspect ratio
/// 3) Pad to ONNX expected size
/// 4) Convert BGR to RGB
/// 5) Convert to normalized CHW float tensor
/// @param image_ input image in BGR interleaved HWC layout
/// @param longEdgeSize_ target size for the image long edge
/// @param expectedHeight_ model input height
/// @param expectedWidth_ model input width
/// @param normalizeMean_ mean values per channel
/// @param normalizeStdDev_ standard deviation values per channel
/// @return Tensor in CHW layout.
std::vector<float> image_to_tensor(
    const Image& image_,
    const int longEdgeSize_,
    const int expectedHeight_,
    const int expectedWidth_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_);

}  // namespace image_utils
}  // namespace depth_inference

#endif  // IMAGE_UTILS_HPP
