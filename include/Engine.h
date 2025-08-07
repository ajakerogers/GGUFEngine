#pragma once

#include <string>
#include <memory>
#include <vector>

namespace GGUFEngine {

class GGUFLoader;
class InferenceSession;
class MetalBackend;

class Engine {
public:
    Engine();
    ~Engine();
    
    // Model loading
    bool loadModel(const std::string& modelPath);
    bool isModelLoaded() const;
    
    // Inference
    std::string generate(const std::string& prompt, int maxTokens = 100);
    std::string generateWithContext(const std::vector<std::string>& context, int maxTokens = 100);
    
    // Configuration
    void setTemperature(float temp);
    void setTopP(float topP);
    void setMaxTokens(int maxTokens);
    
    // Performance
    void enableGPU(bool enable);
    bool isGPUEnabled() const;
    
    // Memory management
    void clearCache();
    size_t getMemoryUsage() const;

private:
    std::unique_ptr<GGUFLoader> loader_;
    std::unique_ptr<InferenceSession> session_;
    std::unique_ptr<MetalBackend> gpuBackend_;
    
    bool modelLoaded_;
    bool gpuEnabled_;
    float temperature_;
    float topP_;
    int maxTokens_;
    
    // Internal methods
    bool initializeGPU();
    void setupInferenceSession();
};

} // namespace GGUFEngine 