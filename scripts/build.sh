#!/bin/bash

# GGUFEngine Build Script for macOS
# This script builds the GGUF inference engine with Metal GPU support

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"
SRC_DIR="${PROJECT_ROOT}/src"
INCLUDE_DIR="${PROJECT_ROOT}/include"
METAL_DIR="${PROJECT_ROOT}/metal"
UTILS_DIR="${PROJECT_ROOT}/utils"

# Compiler settings
CXX="clang++"
CXXFLAGS="-std=c++17 -O3 -Wall -Wextra -fPIC"
METALFLAGS="-framework Metal -framework MetalKit -framework Foundation -framework CoreGraphics"
INCLUDES="-I${INCLUDE_DIR} -I${SRC_DIR}"

# Create build directory
echo -e "${GREEN}Creating build directory...${NC}"
mkdir -p "${BUILD_DIR}"

# Compile Metal shaders
echo -e "${GREEN}Compiling Metal shaders...${NC}"
xcrun metal -c "${METAL_DIR}/MatMulKernel.metal" -o "${BUILD_DIR}/MatMulKernel.air"
xcrun metal -c "${METAL_DIR}/Q4MatMulKernel.metal" -o "${BUILD_DIR}/Q4MatMulKernel.air"
xcrun metal -c "${METAL_DIR}/ActivationKernel.metal" -o "${BUILD_DIR}/ActivationKernel.air"
xcrun metal -c "${METAL_DIR}/RMSNormKernel.metal" -o "${BUILD_DIR}/RMSNormKernel.air"
xcrun metal -c "${METAL_DIR}/RotaryEmbeddingKernel.metal" -o "${BUILD_DIR}/RotaryEmbeddingKernel.air"
xcrun metal -c "${METAL_DIR}/KVCacheKernel.metal" -o "${BUILD_DIR}/KVCacheKernel.air"

# Link Metal libraries
echo -e "${GREEN}Linking Metal libraries...${NC}"
xcrun metallib "${BUILD_DIR}/MatMulKernel.air" -o "${BUILD_DIR}/MatMulKernel.metallib"
xcrun metallib "${BUILD_DIR}/Q4MatMulKernel.air" -o "${BUILD_DIR}/Q4MatMulKernel.metallib"
xcrun metallib "${BUILD_DIR}/ActivationKernel.air" -o "${BUILD_DIR}/ActivationKernel.metallib"
xcrun metallib "${BUILD_DIR}/RMSNormKernel.air" -o "${BUILD_DIR}/RMSNormKernel.metallib"
xcrun metallib "${BUILD_DIR}/RotaryEmbeddingKernel.air" -o "${BUILD_DIR}/RotaryEmbeddingKernel.metallib"
xcrun metallib "${BUILD_DIR}/KVCacheKernel.air" -o "${BUILD_DIR}/KVCacheKernel.metallib"

# Compile C++ source files
echo -e "${GREEN}Compiling C++ source files...${NC}"

# Core source files
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/Engine.cpp" -o "${BUILD_DIR}/Engine.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/GGUFLoader.cpp" -o "${BUILD_DIR}/GGUFLoader.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/Tensor.cpp" -o "${BUILD_DIR}/Tensor.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/Quantization.cpp" -o "${BUILD_DIR}/Quantization.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/Layer.cpp" -o "${BUILD_DIR}/Layer.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/MatMul.cpp" -o "${BUILD_DIR}/MatMul.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/InferenceSession.cpp" -o "${BUILD_DIR}/InferenceSession.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/MemoryManager.cpp" -o "${BUILD_DIR}/MemoryManager.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/KVCache.cpp" -o "${BUILD_DIR}/KVCache.o"

# Metal backend (Objective-C++)
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/MetalBackend.mm" -o "${BUILD_DIR}/MetalBackend.o"

# Utility files
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${UTILS_DIR}/Logger.cpp" -o "${BUILD_DIR}/Logger.o"
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${UTILS_DIR}/Profiler.cpp" -o "${BUILD_DIR}/Profiler.o"

# Main executable
"${CXX}" ${CXXFLAGS} ${INCLUDES} -c "${SRC_DIR}/main.cpp" -o "${BUILD_DIR}/main.o"

# Link everything together
echo -e "${GREEN}Linking executable...${NC}"
"${CXX}" ${CXXFLAGS} \
    "${BUILD_DIR}"/*.o \
    ${METALFLAGS} \
    -o "${BUILD_DIR}/gguf_engine"

# Clean up object files
echo -e "${GREEN}Cleaning up object files...${NC}"
rm -f "${BUILD_DIR}"/*.o
rm -f "${BUILD_DIR}"/*.air

echo -e "${GREEN}Build completed successfully!${NC}"
echo -e "${YELLOW}Executable: ${BUILD_DIR}/gguf_engine${NC}"
echo -e "${YELLOW}Metal libraries: ${BUILD_DIR}/*.metallib${NC}"

# Optional: Run a quick test if a model is available
if [ -f "${PROJECT_ROOT}/models/phi-2-q4_0.gguf" ]; then
    echo -e "${GREEN}Running quick test...${NC}"
    "${BUILD_DIR}/gguf_engine" "${PROJECT_ROOT}/models/phi-2-q4_0.gguf" "Hello"
else
    echo -e "${YELLOW}No test model found. Download a GGUF model to test the engine.${NC}"
fi 