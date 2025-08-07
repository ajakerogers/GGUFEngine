#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace GGUFEngine {

struct GGUFMetadata {
    std::string modelName;
    std::string modelFamily;
    uint32_t contextLength;
    uint32_t embeddingLength;
    uint32_t numLayers;
    uint32_t numHeads;
    uint32_t numKVHeads;
    uint32_t vocabSize;
    float ropeFreqBase;
    uint32_t ropeDimension;
};

struct GGUFTensor {
    std::string name;
    std::vector<uint32_t> shape;
    uint32_t dataType;
    uint64_t offset;
    uint64_t size;
    std::vector<uint8_t> data;
};

class GGUFLoader {
public:
    GGUFLoader();
    ~GGUFLoader();
    
    // Model loading
    bool loadFromFile(const std::string& filePath);
    bool loadFromMemory(const std::vector<uint8_t>& data);
    
    // Metadata access
    const GGUFMetadata& getMetadata() const;
    bool hasMetadata() const;
    
    // Tensor access
    const GGUFTensor* getTensor(const std::string& name) const;
    std::vector<std::string> getTensorNames() const;
    
    // Model information
    size_t getModelSize() const;
    uint32_t getVocabSize() const;
    uint32_t getContextLength() const;
    
    // Validation
    bool validateModel() const;
    std::string getLastError() const;

private:
    GGUFMetadata metadata_;
    std::unordered_map<std::string, GGUFTensor> tensors_;
    std::vector<uint8_t> modelData_;
    mutable std::string lastError_;
    bool metadataLoaded_;
    
    // Internal parsing methods
    bool parseHeader(size_t& offset);
    bool parseMetadata(size_t& offset);
    bool parseTensors(size_t& offset);
    bool validateTensor(const GGUFTensor& tensor) const;
    
    // Helper methods
    template<typename T>
    T readValue(size_t& offset) const;
    std::string readString(size_t& offset, uint64_t length) const;
    
    // Compute payload size for different value types
    size_t computePayloadSize(uint32_t valueType, size_t& offset) const;
    
    // Metadata parsing
    void parseMetadataValue(const std::string& key, const std::string& value);
    void parseMetadataValue(const std::string& key, uint32_t value);
    void parseMetadataValue(const std::string& key, uint64_t value);
    void parseMetadataValue(const std::string& key, float value);
    void parseMetadataValue(const std::string& key, const std::vector<uint32_t>& value);
};

} // namespace GGUFEngine 