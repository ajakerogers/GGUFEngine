#pragma once

#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include "Tensor.h"

namespace GGUFEngine {

class MetalBackend {
public:
    MetalBackend();
    ~MetalBackend();
    
    // Initialization
    bool initialize();
    bool isInitialized() const;
    
    // Device management
    bool selectDevice(const std::string& deviceName = "");
    std::vector<std::string> getAvailableDevices() const;
    std::string getCurrentDevice() const;
    
    // Memory management
    bool allocateBuffer(size_t size, void** buffer);
    void deallocateBuffer(void* buffer);
    bool copyToGPU(const void* data, void* gpuBuffer, size_t size);
    bool copyFromGPU(void* data, const void* gpuBuffer, size_t size);
    
    // Kernel execution
    bool executeMatMul(const Tensor& A, const Tensor& B, Tensor& C);
    bool executeQ4MatMul(const Tensor& A, const Tensor& B, Tensor& C);
    bool executeActivation(const Tensor& input, Tensor& output, const std::string& activation);
    bool executeRMSNorm(const Tensor& input, const Tensor& weight, Tensor& output);
    bool executeRotaryEmbedding(Tensor& input, uint32_t position, uint32_t dim);
    
    // Pipeline management
    bool loadShaders();
    bool compileKernel(const std::string& kernelName);
    
    // Performance
    void beginProfiling();
    void endProfiling();
    double getLastKernelTime() const;
    
    // Error handling
    std::string getLastError() const;
    void clearErrors();

private:
    // State
    bool initialized_;
    std::string lastError_;
    double lastKernelTime_;
    
    // Utility
    void logError(const std::string& error);
    size_t alignTo(size_t size, size_t alignment);
};

} // namespace GGUFEngine 