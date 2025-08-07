#pragma once

#include <memory>
#include <vector>
#include <string>
#include <cstdint>

namespace GGUFEngine {

class KVCache;

class InferenceSession {
public:
    InferenceSession();
    ~InferenceSession();
    
    // Configuration
    void setModelConfig(uint32_t contextLength, uint32_t numLayers, uint32_t numHeads);
    void setContextLength(uint32_t length);
    void setMaxTokens(uint32_t maxTokens);
    
    // State management
    void clearCache();
    void reset();
    bool isInitialized() const;
    
    // Inference
    bool processToken(uint32_t tokenId);
    std::vector<uint32_t> getNextTokens(uint32_t count);
    
    // Memory management
    size_t getMemoryUsage() const;
    void setMemoryLimit(size_t limit);

private:
    std::unique_ptr<KVCache> kvCache_;
    
    uint32_t contextLength_;
    uint32_t numLayers_;
    uint32_t numHeads_;
    uint32_t maxTokens_;
    uint32_t currentPosition_;
    
    bool initialized_;
    size_t memoryLimit_;
    
    // Internal methods
    void initializeCache();
    bool validateState() const;
};

} // namespace GGUFEngine 