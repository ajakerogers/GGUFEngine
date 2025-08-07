#pragma once

#include <vector>
#include <memory>
#include <cstdint>

namespace GGUFEngine {

class KVCache {
public:
    KVCache(uint32_t contextLength, uint32_t numLayers, uint32_t numHeads);
    ~KVCache();
    
    // Cache management
    void clear();
    void reset();
    bool isInitialized() const;
    
    // Data access
    bool setKey(uint32_t layer, uint32_t head, uint32_t position, float value);
    bool setValue(uint32_t layer, uint32_t head, uint32_t position, float value);
    float getKey(uint32_t layer, uint32_t head, uint32_t position) const;
    float getValue(uint32_t layer, uint32_t head, uint32_t position) const;
    
    // Batch operations
    bool setKeys(uint32_t layer, uint32_t head, uint32_t position, const std::vector<float>& keys);
    bool setValues(uint32_t layer, uint32_t head, uint32_t position, const std::vector<float>& values);
    std::vector<float> getKeys(uint32_t layer, uint32_t head, uint32_t position, uint32_t count) const;
    std::vector<float> getValues(uint32_t layer, uint32_t head, uint32_t position, uint32_t count) const;
    
    // Memory management
    size_t getMemoryUsage() const;
    void setMemoryLimit(size_t limit);
    
    // Configuration
    uint32_t getContextLength() const;
    uint32_t getNumLayers() const;
    uint32_t getNumHeads() const;

private:
    std::vector<std::vector<std::vector<float>>> keyCache_;   // [layer][head][position]
    std::vector<std::vector<std::vector<float>>> valueCache_; // [layer][head][position]
    
    uint32_t contextLength_;
    uint32_t numLayers_;
    uint32_t numHeads_;
    uint32_t headDimension_;
    
    bool initialized_;
    size_t memoryLimit_;
    
    // Internal methods
    bool validateIndices(uint32_t layer, uint32_t head, uint32_t position) const;
    void initializeCache();
    size_t calculateMemoryUsage() const;
};

} // namespace GGUFEngine 