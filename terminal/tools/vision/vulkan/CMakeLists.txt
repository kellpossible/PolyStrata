# tools/vision/vulkan - strata-vision-vk: a picture reader for AMD integrated GPUs (a Radeon 680M, gfx1035), on ggml's Vulkan backend.
#
# strata-vision's own tower has no Vulkan backend, and ROCm on an RDNA2 iGPU is unofficial; this reader is llama.cpp's clip (mtmd's
# encoder) at the pin setup.py names (LLAMA_CPP_COMMIT), built with GGML_VULKAN, behind strata-vision's protocol.  The vendored
# engine/third_party/strata-llama has no ggml-vulkan, so LLAMA_DIR names a llama.cpp checkout at that commit.
#
#   cmake -S terminal/tools/vision/vulkan -B build-vision-vk -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/path/to/llama.cpp
#   cmake --build build-vision-vk -j
#   cp build-vision-vk/bin/strata-vision-vk terminal/engine-poly/
#
# Needs a C++17 compiler, Vulkan's headers and loader, and glslc (Fedora: vulkan-headers vulkan-loader-devel glslc spirv-headers-devel).
# The program links ggml statically: at run time it needs only libvulkan and the GPU's Vulkan driver (Mesa's RADV).
cmake_minimum_required(VERSION 3.21)
project(strata_vision_vk C CXX)

set(LLAMA_DIR "" CACHE PATH "llama.cpp checkout at setup.py's LLAMA_CPP_COMMIT (with ggml/src/ggml-vulkan)")
if(NOT LLAMA_DIR OR NOT EXISTS "${LLAMA_DIR}/ggml/src/ggml-vulkan")
  message(FATAL_ERROR "strata-vision-vk: set LLAMA_DIR to a llama.cpp checkout at setup.py's LLAMA_CPP_COMMIT")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(_o LLAMA_BUILD_COMMON LLAMA_BUILD_TOOLS LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_OPENSSL LLAMA_CURL
           GGML_BACKEND_DL GGML_CUDA GGML_HIP GGML_SYCL GGML_METAL GGML_OPENMP)
  set(${_o} OFF CACHE BOOL "" FORCE)
endforeach()
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)

add_executable(strata-vision-vk strata_vision_vk.cpp)
target_link_libraries(strata-vision-vk PRIVATE mtmd llama)
target_include_directories(strata-vision-vk PRIVATE ${LLAMA_DIR}/tools/mtmd ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/include)
target_compile_features(strata-vision-vk PRIVATE cxx_std_17)
set_target_properties(strata-vision-vk PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
