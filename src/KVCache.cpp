#include "KVCache.h"
#include "../utils/Logger.h"
#include <stdexcept>

namespace GGUFEngine {

KVCache::KVCache(uint32_t contextLength, uint32_t numLayers, uint32_t numHeads)
    : contextLength_(contextLength)
    , numLayers_(numLayers)
    , numHeads_(numHeads)
    , headDimension_(64)  // Default head dimension
    , initialized_(false)
    , memoryLimit_(0) {
    LOG_INFO("Creating KV cache - Context: " + std::to_string(contextLength) + 
             ", Layers: " + std::to_string(numLayers) + 
             ", Heads: " + std::to_string(numHeads));
    
    initializeCache();
}

KVCache::~KVCache() {
    LOG_INFO("Destroying KV cache");
}

void KVCache::clear() {
    try {
        for (auto& layer : keyCache_) {
            for (auto& head : layer) {
                std::fill(head.begin(), head.end(), 0.0f);
            }
        }
        
        for (auto& layer : valueCache_) {
            for (auto& head : layer) {
                std::fill(head.begin(), head.end(), 0.0f);
            }
        }
        
        LOG_INFO("KV cache cleared");
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception during cache clear: " + std::string(e.what()));
    }
}

void KVCache::reset() {
    clear();
    initialized_ = false;
    LOG_INFO("KV cache reset");
}

bool KVCache::isInitialized() const {
    return initialized_;
}

bool KVCache::setKey(uint32_t layer, uint32_t head, uint32_t position, float value) {
    if (!validateIndices(layer, head, position)) {
        return false;
    }
    
    try {
        keyCache_[layer][head][position] = value;
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception setting key: " + std::string(e.what()));
        return false;
    }
}

bool KVCache::setValue(uint32_t layer, uint32_t head, uint32_t position, float value) {
    if (!validateIndices(layer, head, position)) {
        return false;
    }
    
    try {
        valueCache_[layer][head][position] = value;
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception setting value: " + std::string(e.what()));
        return false;
    }
}

float KVCache::getKey(uint32_t layer, uint32_t head, uint32_t position) const {
    if (!validateIndices(layer, head, position)) {
        return 0.0f;
    }
    
    try {
        return keyCache_[layer][head][position];
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception getting key: " + std::string(e.what()));
        return 0.0f;
    }
}

float KVCache::getValue(uint32_t layer, uint32_t head, uint32_t position) const {
    if (!validateIndices(layer, head, position)) {
        return 0.0f;
    }
    
    try {
        return valueCache_[layer][head][position];
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception getting value: " + std::string(e.what()));
        return 0.0f;
    }
}

bool KVCache::setKeys(uint32_t layer, uint32_t head, uint32_t position, const std::vector<float>& keys) {
    if (!validateIndices(layer, head, position) || position + keys.size() > contextLength_) {
        return false;
    }
    
    try {
        for (size_t i = 0; i < keys.size(); i++) {
            keyCache_[layer][head][position + i] = keys[i];
        }
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception setting keys: " + std::string(e.what()));
        return false;
    }
}

bool KVCache::setValues(uint32_t layer, uint32_t head, uint32_t position, const std::vector<float>& values) {
    if (!validateIndices(layer, head, position) || position + values.size() > contextLength_) {
        return false;
    }
    
    try {
        for (size_t i = 0; i < values.size(); i++) {
            valueCache_[layer][head][position + i] = values[i];
        }
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception setting values: " + std::string(e.what()));
        return false;
    }
}

std::vector<float> KVCache::getKeys(uint32_t layer, uint32_t head, uint32_t position, uint32_t count) const {
    if (!validateIndices(layer, head, position) || position + count > contextLength_) {
        return {};
    }
    
    try {
        std::vector<float> keys;
        keys.reserve(count);
        
        for (uint32_t i = 0; i < count; i++) {
            keys.push_back(keyCache_[layer][head][position + i]);
        }
        
        return keys;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception getting keys: " + std::string(e.what()));
        return {};
    }
}

std::vector<float> KVCache::getValues(uint32_t layer, uint32_t head, uint32_t position, uint32_t count) const {
    if (!validateIndices(layer, head, position) || position + count > contextLength_) {
        return {};
    }
    
    try {
        std::vector<float> values;
        values.reserve(count);
        
        for (uint32_t i = 0; i < count; i++) {
            values.push_back(valueCache_[layer][head][position + i]);
        }
        
        return values;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception getting values: " + std::string(e.what()));
        return {};
    }
}

size_t KVCache::getMemoryUsage() const {
    return calculateMemoryUsage();
}

void KVCache::setMemoryLimit(size_t limit) {
    memoryLimit_ = limit;
    LOG_INFO("KV cache memory limit set to: " + std::to_string(limit) + " bytes");
}

uint32_t KVCache::getContextLength() const {
    return contextLength_;
}

uint32_t KVCache::getNumLayers() const {
    return numLayers_;
}

uint32_t KVCache::getNumHeads() const {
    return numHeads_;
}

bool KVCache::validateIndices(uint32_t layer, uint32_t head, uint32_t position) const {
    if (!initialized_) {
        LOG_ERROR("KV cache not initialized");
        return false;
    }
    
    if (layer >= numLayers_) {
        LOG_ERROR("Layer index out of bounds: " + std::to_string(layer));
        return false;
    }
    
    if (head >= numHeads_) {
        LOG_ERROR("Head index out of bounds: " + std::to_string(head));
        return false;
    }
    
    if (position >= contextLength_) {
        LOG_ERROR("Position index out of bounds: " + std::to_string(position));
        return false;
    }
    
    return true;
}

void KVCache::initializeCache() {
    try {
        // Initialize key cache
        keyCache_.resize(numLayers_);
        for (auto& layer : keyCache_) {
            layer.resize(numHeads_);
            for (auto& head : layer) {
                head.resize(contextLength_, 0.0f);
            }
        }
        
        // Initialize value cache
        valueCache_.resize(numLayers_);
        for (auto& layer : valueCache_) {
            layer.resize(numHeads_);
            for (auto& head : layer) {
                head.resize(contextLength_, 0.0f);
            }
        }
        
        initialized_ = true;
        LOG_INFO("KV cache initialized successfully");
        
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to initialize KV cache: " + std::string(e.what()));
        initialized_ = false;
    }
}

size_t KVCache::calculateMemoryUsage() const {
    if (!initialized_) {
        return 0;
    }
    
    size_t usage = 0;
    
    // Key cache memory
    usage += numLayers_ * numHeads_ * contextLength_ * sizeof(float);
    
    // Value cache memory
    usage += numLayers_ * numHeads_ * contextLength_ * sizeof(float);
    
    return usage;
}

} // namespace GGUFEngine 