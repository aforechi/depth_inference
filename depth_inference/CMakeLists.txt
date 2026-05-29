# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# ---------------------------------------------------------------------------
# create the depth_inference library

if(BUILD_SHARED)
  set(DEPTH_INFERENCE_LIBRARY_TYPE SHARED)
else()
  set(DEPTH_INFERENCE_LIBRARY_TYPE STATIC)
endif()

add_library(depth_inference ${DEPTH_INFERENCE_LIBRARY_TYPE}
  src/depth_inference.cpp
  src/inference_session.cpp
  src/image_utils.cpp
  src/models/mast3r.cpp
)

target_include_directories(depth_inference
PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/depth_inference>
)

target_link_libraries(depth_inference
PRIVATE
  onnxruntime
)

target_compile_definitions(depth_inference
PUBLIC
  $<BUILD_INTERFACE:DEPTH_INFERENCE_ASSETS_DIR=\"${CMAKE_SOURCE_DIR}/assets\">
  $<INSTALL_INTERFACE:DEPTH_INFERENCE_ASSETS_DIR=\"${CMAKE_INSTALL_PREFIX}/share/depth_inference/assets\">
)

# ---------------------------------------------------------------------------
# install the depth_inference library

install(
  DIRECTORY
    ${CMAKE_CURRENT_SOURCE_DIR}/include/
  DESTINATION ${CMAKE_INSTALL_PREFIX}/include/depth_inference/depth_inference)

install(
  DIRECTORY
    ${CMAKE_SOURCE_DIR}/assets/
  DESTINATION ${CMAKE_INSTALL_PREFIX}/share/depth_inference/assets)
