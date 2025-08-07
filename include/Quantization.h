#pragma once

#include <vector>
#include <cstdint>
#include "Tensor.h"

namespace GGUFEngine {

// Q4 quantization structures
struct Q4_0Block {
    float d;           // delta
    uint8_t qs[32];    // quantized values
};

struct Q4_1Block {
    float d;           // delta
    float m;           // min
    uint8_t qs[32];    // quantized values
};

struct Q8_0Block {
    float d;           // delta
    int8_t qs[32];     // quantized values
};

struct Q8_1Block {
    float d;           // delta
    float s;           // scale
    int8_t qs[32];     // quantized values
};

class Quantization {
public:
    // Q4 quantization
    static void quantizeQ4_0(const float* input, Q4_0Block* output, size_t size);
    static void dequantizeQ4_0(const Q4_0Block* input, float* output, size_t size);
    
    static void quantizeQ4_1(const float* input, Q4_1Block* output, size_t size);
    static void dequantizeQ4_1(const Q4_1Block* input, float* output, size_t size);
    
    // Q8 quantization
    static void quantizeQ8_0(const float* input, Q8_0Block* output, size_t size);
    static void dequantizeQ8_0(const Q8_0Block* input, float* output, size_t size);
    
    static void quantizeQ8_1(const float* input, Q8_1Block* output, size_t size);
    static void dequantizeQ8_1(const Q8_1Block* input, float* output, size_t size);
    
    // Tensor-based quantization
    static Tensor quantizeTensor(const Tensor& input, DataType targetType);
    static Tensor dequantizeTensor(const Tensor& input, DataType targetType);
    
    // Utility functions
    static size_t getBlockSize(DataType dtype);
    static size_t getQuantizedSize(size_t originalSize, DataType dtype);
    static float getQuantizationError(const float* original, const float* quantized, size_t size);
    
    // Validation
    static bool isValidQuantizationType(DataType dtype);
    static std::string getQuantizationInfo(DataType dtype);

private:
    // Helper methods for finding min/max values
    static void findMinMax(const float* data, size_t size, float& min, float& max);
    
    // Helper methods for scaling
    static float calculateDelta(float min, float max, int bits);
    static float calculateScale(float min, float max);
    
    // Block processing
    static void processBlockQ4_0(const float* input, Q4_0Block* output);
    static void processBlockQ4_1(const float* input, Q4_1Block* output);
    static void processBlockQ8_0(const float* input, Q8_0Block* output);
    static void processBlockQ8_1(const float* input, Q8_1Block* output);
};

} // namespace GGUFEngine 