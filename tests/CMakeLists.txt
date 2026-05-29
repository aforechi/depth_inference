# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(dummy_test
  dummy_test.cpp
)

target_link_libraries(dummy_test
  PRIVATE depth_inference GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(dummy_test)
