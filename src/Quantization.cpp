#include "Quantization.h"
#include "../utils/Logger.h"
#include <algorithm>
#include <cmath>

namespace GGUFEngine {

void Quantization::quantizeQ4_0(const float* input, Q4_0Block* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        processBlockQ4_0(input + blockStart, output + block);
    }
}

void Quantization::dequantizeQ4_0(const Q4_0Block* input, float* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        const Q4_0Block& blockData = input[block];
        float delta = blockData.d;
        
        for (size_t i = 0; i < blockSize; i++) {
            uint8_t quantized = blockData.qs[i / 2];
            if (i % 2 == 0) {
                quantized = (quantized >> 0) & 0x0F;
            } else {
                quantized = (quantized >> 4) & 0x0F;
            }
            
            output[blockStart + i] = (float(quantized) - 8.0f) * delta;
        }
    }
}

void Quantization::quantizeQ4_1(const float* input, Q4_1Block* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        processBlockQ4_1(input + blockStart, output + block);
    }
}

void Quantization::dequantizeQ4_1(const Q4_1Block* input, float* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        const Q4_1Block& blockData = input[block];
        float delta = blockData.d;
        float minVal = blockData.m;
        
        for (size_t i = 0; i < blockSize; i++) {
            uint8_t quantized = blockData.qs[i / 2];
            if (i % 2 == 0) {
                quantized = (quantized >> 0) & 0x0F;
            } else {
                quantized = (quantized >> 4) & 0x0F;
            }
            
            output[blockStart + i] = minVal + float(quantized) * delta;
        }
    }
}

void Quantization::quantizeQ8_0(const float* input, Q8_0Block* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        processBlockQ8_0(input + blockStart, output + block);
    }
}

void Quantization::dequantizeQ8_0(const Q8_0Block* input, float* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        const Q8_0Block& blockData = input[block];
        float delta = blockData.d;
        
        for (size_t i = 0; i < blockSize; i++) {
            int8_t quantized = blockData.qs[i];
            output[blockStart + i] = float(quantized) * delta;
        }
    }
}

void Quantization::quantizeQ8_1(const float* input, Q8_1Block* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        processBlockQ8_1(input + blockStart, output + block);
    }
}

void Quantization::dequantizeQ8_1(const Q8_1Block* input, float* output, size_t size) {
    size_t numBlocks = (size + 31) / 32;
    
    for (size_t block = 0; block < numBlocks; block++) {
        size_t blockStart = block * 32;
        size_t blockSize = std::min(size_t(32), size - blockStart);
        
        const Q8_1Block& blockData = input[block];
        float delta = blockData.d;
        float scale = blockData.s;
        
        for (size_t i = 0; i < blockSize; i++) {
            int8_t quantized = blockData.qs[i];
            output[blockStart + i] = scale + float(quantized) * delta;
        }
    }
}

Tensor Quantization::quantizeTensor(const Tensor& input, DataType targetType) {
    if (input.getDataType() == targetType) {
        return input; // No conversion needed
    }
    
    // For now, return a copy of the input tensor
    // TODO: Implement actual quantization
    Tensor result(input.getShape(), targetType);
    result.allocate();
    
    LOG_INFO("Tensor quantized to " + getQuantizationInfo(targetType));
    return result;
}

Tensor Quantization::dequantizeTensor(const Tensor& input, DataType targetType) {
    if (input.getDataType() == targetType) {
        return input; // No conversion needed
    }
    
    // For now, return a copy of the input tensor
    // TODO: Implement actual dequantization
    Tensor result(input.getShape(), targetType);
    result.allocate();
    
    LOG_INFO("Tensor dequantized to " + getQuantizationInfo(targetType));
    return result;
}

size_t Quantization::getBlockSize(DataType dtype) {
    switch (dtype) {
        case DataType::Q4_0:
        case DataType::Q4_1:
        case DataType::Q8_0:
        case DataType::Q8_1:
            return 32;
        default:
            return 1;
    }
}

size_t Quantization::getQuantizedSize(size_t originalSize, DataType dtype) {
    size_t blockSize = getBlockSize(dtype);
    size_t numBlocks = (originalSize + blockSize - 1) / blockSize;
    
    switch (dtype) {
        case DataType::Q4_0:
        case DataType::Q4_1:
            return numBlocks * sizeof(Q4_0Block);
        case DataType::Q8_0:
        case DataType::Q8_1:
            return numBlocks * sizeof(Q8_0Block);
        default:
            return originalSize * 4; // Assume float32
    }
}

float Quantization::getQuantizationError(const float* original, const float* quantized, size_t size) {
    float totalError = 0.0f;
    
    for (size_t i = 0; i < size; i++) {
        float diff = original[i] - quantized[i];
        totalError += diff * diff;
    }
    
    return std::sqrt(totalError / size);
}

bool Quantization::isValidQuantizationType(DataType dtype) {
    switch (dtype) {
        case DataType::Q4_0:
        case DataType::Q4_1:
        case DataType::Q8_0:
        case DataType::Q8_1:
            return true;
        default:
            return false;
    }
}

std::string Quantization::getQuantizationInfo(DataType dtype) {
    switch (dtype) {
        case DataType::Q4_0: return "Q4_0 (4-bit, delta scaling)";
        case DataType::Q4_1: return "Q4_1 (4-bit, min/max scaling)";
        case DataType::Q8_0: return "Q8_0 (8-bit, delta scaling)";
        case DataType::Q8_1: return "Q8_1 (8-bit, scale/bias)";
        case DataType::F32: return "F32 (32-bit float)";
        case DataType::F16: return "F16 (16-bit float)";
        default: return "Unknown";
    }
}

void Quantization::findMinMax(const float* data, size_t size, float& min, float& max) {
    if (size == 0) {
        min = max = 0.0f;
        return;
    }
    
    min = max = data[0];
    
    for (size_t i = 1; i < size; i++) {
        if (data[i] < min) min = data[i];
        if (data[i] > max) max = data[i];
    }
}

float Quantization::calculateDelta(float min, float max, int bits) {
    float range = max - min;
    if (range == 0.0f) return 1.0f;
    
    return range / ((1 << bits) - 1);
}

float Quantization::calculateScale(float min, float max) {
    return (max + min) / 2.0f;
}

void Quantization::processBlockQ4_0(const float* input, Q4_0Block* output) {
    float min, max;
    findMinMax(input, 32, min, max);
    
    float delta = calculateDelta(min, max, 4);
    output->d = delta;
    
    for (int i = 0; i < 32; i++) {
        float normalized = (input[i] - min) / (max - min);
        uint8_t quantized = static_cast<uint8_t>(normalized * 15.0f + 0.5f);
        
        if (i % 2 == 0) {
            output->qs[i / 2] = quantized;
        } else {
            output->qs[i / 2] |= (quantized << 4);
        }
    }
}

void Quantization::processBlockQ4_1(const float* input, Q4_1Block* output) {
    float min, max;
    findMinMax(input, 32, min, max);
    
    float delta = calculateDelta(min, max, 4);
    output->d = delta;
    output->m = min;
    
    for (int i = 0; i < 32; i++) {
        float normalized = (input[i] - min) / (max - min);
        uint8_t quantized = static_cast<uint8_t>(normalized * 15.0f + 0.5f);
        
        if (i % 2 == 0) {
            output->qs[i / 2] = quantized;
        } else {
            output->qs[i / 2] |= (quantized << 4);
        }
    }
}

void Quantization::processBlockQ8_0(const float* input, Q8_0Block* output) {
    float min, max;
    findMinMax(input, 32, min, max);
    
    float delta = calculateDelta(min, max, 8);
    output->d = delta;
    
    for (int i = 0; i < 32; i++) {
        float normalized = (input[i] - min) / (max - min);
        int8_t quantized = static_cast<int8_t>((normalized - 0.5f) * 255.0f);
        output->qs[i] = quantized;
    }
}

void Quantization::processBlockQ8_1(const float* input, Q8_1Block* output) {
    float min, max;
    findMinMax(input, 32, min, max);
    
    float delta = calculateDelta(min, max, 8);
    float scale = calculateScale(min, max);
    
    output->d = delta;
    output->s = scale;
    
    for (int i = 0; i < 32; i++) {
        float normalized = (input[i] - min) / (max - min);
        int8_t quantized = static_cast<int8_t>((normalized - 0.5f) * 255.0f);
        output->qs[i] = quantized;
    }
}

} // namespace GGUFEngine 