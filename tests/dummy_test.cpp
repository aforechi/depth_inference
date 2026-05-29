/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file dummy_test.cpp
/// @brief Defines smoke tests for depth-inference public API allocation paths.
/// @details Exercises creation and destruction of core output containers and
/// the backend factory object. The tests validate that basic ownership and
/// teardown flows do not throw exceptions. This provides a lightweight sanity
/// check for library wiring in CI and local builds.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <cstddef>

#include <gtest/gtest.h>
#include <depth_inference.hpp>

/// @brief Verifies `PointMap` allocation and deallocation are exception-safe.
TEST(AllocateAndDeallocate, PointMap) {
  bool ok = false;
  EXPECT_NO_THROW({
    depth_inference::PointMap::shared_ptr pointMap =
        depth_inference::PointMap::make_shared(
            std::vector<float>{0.0f, 0.0f, 0.0f},
            std::array<int, 3>{1, 1, 3});
    pointMap.reset();
    ok = true;
  });
  EXPECT_TRUE(ok);
}

/// @brief Verifies `PointConfidenceMap` allocation is exception-safe.
TEST(AllocateAndDeallocate, PointConfidenceMap) {
  bool ok = false;
  EXPECT_NO_THROW({
    depth_inference::PointConfidenceMap::shared_ptr pointConfidenceMap =
        depth_inference::PointConfidenceMap::make_shared(
            std::vector<float>{0.0f, 0.0f, 0.0f},
            std::array<int, 2>{1, 3});
    pointConfidenceMap.reset();
    ok = true;
  });
  EXPECT_TRUE(ok);
}

/// @brief Verifies backend creation and reset via factory are exception-safe.
TEST(AllocateAndDeallocate, DepthInference) {
  bool ok = false;
  EXPECT_NO_THROW({
    depth_inference::DepthInference::Config config;
    config._method = depth_inference::DepthInferenceMethod::MAST3R;
    depth_inference::DepthInference::shared_ptr depthInference =
        depth_inference::DepthInference::create(config);
    depthInference.reset();
    ok = true;
  });
  EXPECT_TRUE(ok);
}
