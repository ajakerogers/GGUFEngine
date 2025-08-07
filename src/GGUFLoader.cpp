#include "GGUFLoader.h"
#include "../utils/Logger.h"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <algorithm>

namespace GGUFEngine {

// GGUF file format constants
const uint32_t GGUF_MAGIC = 0x46554747; // "GGUF"
const uint32_t GGUF_VERSION = 3;

// GGUF value types
enum GGUFValueType {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

// GGUF tensor types
enum GGUFTensorType {
    GGUF_TENSOR_TYPE_F32 = 0,
    GGUF_TENSOR_TYPE_F16 = 1,
    GGUF_TENSOR_TYPE_Q4_0 = 2,
    GGUF_TENSOR_TYPE_Q4_1 = 3,
    GGUF_TENSOR_TYPE_Q5_0 = 6,
    GGUF_TENSOR_TYPE_Q5_1 = 7,
    GGUF_TENSOR_TYPE_Q8_0 = 8,
    GGUF_TENSOR_TYPE_Q8_1 = 9,
    GGUF_TENSOR_TYPE_Q2_K = 10,
    GGUF_TENSOR_TYPE_Q3_K = 11,
    GGUF_TENSOR_TYPE_Q4_K = 12,
    GGUF_TENSOR_TYPE_Q5_K = 13,
    GGUF_TENSOR_TYPE_Q6_K = 14,
    GGUF_TENSOR_TYPE_Q8_K = 15,
    GGUF_TENSOR_TYPE_I8 = 16,
    GGUF_TENSOR_TYPE_I16 = 17,
    GGUF_TENSOR_TYPE_I32 = 18,
};

GGUFLoader::GGUFLoader() : metadataLoaded_(false) {
    LOG_INFO("Creating GGUF loader");
}

GGUFLoader::~GGUFLoader() {
    LOG_INFO("Destroying GGUF loader");
}

bool GGUFLoader::loadFromFile(const std::string& filePath) {
    try {
        LOG_INFO("Loading GGUF file: " + filePath);
        
        // Open file
        std::ifstream file(filePath, std::ios::binary);
        if (!file.is_open()) {
            lastError_ = "Failed to open file: " + filePath;
            LOG_ERROR(lastError_);
            return false;
        }
        
        // Read file into memory
        file.seekg(0, std::ios::end);
        size_t fileSize = file.tellg();
        file.seekg(0, std::ios::beg);
        
        modelData_.resize(fileSize);
        file.read(reinterpret_cast<char*>(modelData_.data()), fileSize);
        
        if (file.fail()) {
            lastError_ = "Failed to read file data";
            LOG_ERROR(lastError_);
            return false;
        }
        
        LOG_INFO("File loaded, size: " + std::to_string(fileSize) + " bytes");
        
        // Parse the GGUF file with unified offset handling
        size_t offset = 0;
        if (!parseHeader(offset)) {
            return false;
        }
        
        if (!parseMetadata(offset)) {
            return false;
        }
        
        if (!parseTensors(offset)) {
            return false;
        }
        
        LOG_INFO("GGUF file parsed successfully");
        return true;
        
    } catch (const std::exception& e) {
        lastError_ = "Exception during file loading: " + std::string(e.what());
        LOG_ERROR(lastError_);
        return false;
    }
}

bool GGUFLoader::loadFromMemory(const std::vector<uint8_t>& data) {
    try {
        LOG_INFO("Loading GGUF from memory, size: " + std::to_string(data.size()) + " bytes");
        
        modelData_ = data;
        
        // Parse the GGUF data with unified offset handling
        size_t offset = 0;
        if (!parseHeader(offset)) {
            return false;
        }
        
        if (!parseMetadata(offset)) {
            return false;
        }
        
        if (!parseTensors(offset)) {
            return false;
        }
        
        LOG_INFO("GGUF data parsed successfully");
        return true;
        
    } catch (const std::exception& e) {
        lastError_ = "Exception during memory loading: " + std::string(e.what());
        LOG_ERROR(lastError_);
        return false;
    }
}

const GGUFMetadata& GGUFLoader::getMetadata() const {
    return metadata_;
}

bool GGUFLoader::hasMetadata() const {
    return metadataLoaded_;
}

const GGUFTensor* GGUFLoader::getTensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it != tensors_.end()) {
        return &it->second;
    }
    return nullptr;
}

std::vector<std::string> GGUFLoader::getTensorNames() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    
    for (const auto& pair : tensors_) {
        names.push_back(pair.first);
    }
    
    return names;
}

size_t GGUFLoader::getModelSize() const {
    return modelData_.size();
}

uint32_t GGUFLoader::getVocabSize() const {
    return metadata_.vocabSize;
}

uint32_t GGUFLoader::getContextLength() const {
    return metadata_.contextLength;
}

bool GGUFLoader::validateModel() const {
    if (modelData_.empty()) {
        lastError_ = "No model data loaded";
        return false;
    }
    
    if (!metadataLoaded_) {
        lastError_ = "Metadata not loaded";
        return false;
    }
    
    if (tensors_.empty()) {
        lastError_ = "No tensors found";
        return false;
    }
    
    LOG_INFO("Model validation passed");
    return true;
}

std::string GGUFLoader::getLastError() const {
    return lastError_;
}

bool GGUFLoader::parseHeader(size_t& offset) {
    try {
        if (modelData_.size() < 16) {
            lastError_ = "File too small to be a valid GGUF file";
            return false;
        }
        
        // Check GGUF magic number
        uint32_t magic = readValue<uint32_t>(offset);
        if (magic != GGUF_MAGIC) {
            lastError_ = "Invalid GGUF magic number: 0x" + std::to_string(magic);
            return false;
        }
        
        // Read version
        uint32_t version = readValue<uint32_t>(offset);
        if (version != GGUF_VERSION) {
            lastError_ = "Unsupported GGUF version: " + std::to_string(version);
            return false;
        }
        
        // Read tensor count
        uint64_t tensorCount = readValue<uint64_t>(offset);
        LOG_INFO("GGUF header validated - Version: " + std::to_string(version) + 
                 ", Tensor count: " + std::to_string(tensorCount));
        
        return true;
        
    } catch (const std::exception& e) {
        lastError_ = "Exception during header parsing: " + std::string(e.what());
        return false;
    }
}

bool GGUFLoader::parseMetadata(size_t& offset) {
    try {
        // Parse metadata key-value pairs
        while (offset < modelData_.size()) {
            // Read key length (uint64 in GGUF v3)
            uint64_t keyLength = readValue<uint64_t>(offset);
            if (offset + keyLength > modelData_.size()) {
                lastError_ = "Key length too large at offset " + std::to_string(offset);
                return false;
            }
            
            // Read key
            std::string key = readString(offset, keyLength);
            
            // Debug: Print first few metadata keys
            static int metadataCount = 0;
            if (metadataCount < 10) {
                LOG_INFO("Metadata key " + std::to_string(metadataCount) + ": " + key + " (length: " + std::to_string(keyLength) + ")");
                metadataCount++;
            }
            
            // Read value type
            uint32_t valueType = readValue<uint32_t>(offset);
            
            // Debug: Print value type for first few entries
            if (metadataCount < 10) {
                LOG_INFO("Value type: " + std::to_string(valueType) + " at offset: " + std::to_string(offset));
            }
            
            // Parse value based on type
            switch (valueType) {
                case GGUF_TYPE_UINT32: {
                    uint32_t value = readValue<uint32_t>(offset);
                    parseMetadataValue(key, value);
                    break;
                }
                case GGUF_TYPE_UINT64: {
                    uint64_t value = readValue<uint64_t>(offset);
                    parseMetadataValue(key, value);
                    break;
                }
                case GGUF_TYPE_FLOAT32: {
                    float value = readValue<float>(offset);
                    parseMetadataValue(key, value);
                    break;
                }
                case GGUF_TYPE_STRING: {
                    uint64_t valueLength = readValue<uint64_t>(offset);
                    if (offset + valueLength > modelData_.size()) {
                        lastError_ = "String length too large at offset " + std::to_string(offset);
                        return false;
                    }
                    std::string value = readString(offset, valueLength);
                    parseMetadataValue(key, value);
                    break;
                }
                case GGUF_TYPE_ARRAY: {
                    uint64_t arrayLength = readValue<uint64_t>(offset);
                    uint32_t arrayType = readValue<uint32_t>(offset);
                    
                    // Handle array of uint32 (for shape arrays)
                    if (arrayType == GGUF_TYPE_UINT32) {
                        std::vector<uint32_t> shape;
                        for (uint64_t i = 0; i < arrayLength; i++) {
                            shape.push_back(readValue<uint32_t>(offset));
                        }
                        parseMetadataValue(key, shape);
                    } else {
                        // Skip unknown array types
                        LOG_WARNING("Unknown array type: " + std::to_string(arrayType));
                        // Skip the array data
                        size_t payloadSize = computePayloadSize(arrayType, offset);
                        offset += payloadSize * arrayLength;
                    }
                    break;
                }
                default:
                    // Skip unknown types with proper payload size computation
                    LOG_WARNING("Unknown metadata value type: " + std::to_string(valueType));
                    size_t payloadSize = computePayloadSize(valueType, offset);
                    offset += payloadSize;
                    break;
            }
        }
        
        metadataLoaded_ = true;
        LOG_INFO("Metadata parsed successfully");
        return true;
        
    } catch (const std::exception& e) {
        lastError_ = "Exception during metadata parsing: " + std::string(e.what());
        return false;
    }
}

bool GGUFLoader::parseTensors(size_t& offset) {
    try {
        // Find the start of tensor data by parsing metadata first
        size_t tensorStartOffset = offset;
        
        // Skip through metadata to find tensor section
        while (offset < modelData_.size()) {
            if (offset + 8 > modelData_.size()) {
                lastError_ = "Reached end of data while looking for tensor section";
                return false;
            }
            
            uint64_t keyLength = readValue<uint64_t>(offset);
            if (offset + keyLength > modelData_.size()) {
                lastError_ = "Key length too large while looking for tensor section";
                return false;
            }
            
            std::string key = readString(offset, keyLength);
            
            // Debug: Print first few metadata keys
            if (tensors_.size() == 0) {
                LOG_INFO("Found metadata key: " + key + " (length: " + std::to_string(keyLength) + ")");
            }
            
            // If we find a tensor key, we've reached the tensor section
            if (key.find("tensor.") == 0) {
                LOG_INFO("Found tensor section at offset: " + std::to_string(offset - keyLength - 8));
                // Rewind to the start of this tensor entry
                offset = offset - keyLength - 8;
                break;
            }
            
            // Read value type and skip value
            uint32_t valueType = readValue<uint32_t>(offset);
            
            // Skip value based on type
            switch (valueType) {
                case GGUF_TYPE_UINT32:
                    offset += 4;
                    break;
                case GGUF_TYPE_UINT64:
                    offset += 8;
                    break;
                case GGUF_TYPE_FLOAT32:
                    offset += 4;
                    break;
                case GGUF_TYPE_STRING: {
                    uint64_t valueLength = readValue<uint64_t>(offset);
                    offset += valueLength;
                    break;
                }
                case GGUF_TYPE_ARRAY: {
                    uint64_t arrayLength = readValue<uint64_t>(offset);
                    uint32_t arrayType = readValue<uint32_t>(offset);
                    offset += arrayLength * 4; // Assume uint32 array
                    break;
                }
                default:
                    LOG_WARNING("Unknown value type in tensor parsing: " + std::to_string(valueType));
                    size_t payloadSize = computePayloadSize(valueType, offset);
                    offset += payloadSize;
                    break;
            }
        }
        
        LOG_INFO("Starting tensor parsing at offset: " + std::to_string(offset));
        
        // Now parse tensors
        while (offset < modelData_.size()) {
            if (offset + 8 > modelData_.size()) break;
            
            uint64_t keyLength = readValue<uint64_t>(offset);
            if (offset + keyLength > modelData_.size()) {
                lastError_ = "Key length too large in tensor parsing";
                return false;
            }
            
            std::string key = readString(offset, keyLength);
            
            // Debug: Print first few keys
            if (tensors_.size() < 5) {
                LOG_INFO("Found tensor key: " + key + " (length: " + std::to_string(keyLength) + ")");
            }
            
            // Parse tensor
            GGUFTensor tensor;
            tensor.name = key;
            
            // Read tensor metadata
            uint32_t valueType = readValue<uint32_t>(offset);
            if (valueType == GGUF_TYPE_ARRAY) {
                uint64_t arrayLength = readValue<uint64_t>(offset);
                uint32_t arrayType = readValue<uint32_t>(offset);
                
                if (arrayType == GGUF_TYPE_UINT32) {
                    // Read shape
                    for (uint64_t i = 0; i < arrayLength; i++) {
                        tensor.shape.push_back(readValue<uint32_t>(offset));
                    }
                }
            }
            
            // Read tensor type
            valueType = readValue<uint32_t>(offset);
            if (valueType == GGUF_TYPE_UINT32) {
                tensor.dataType = readValue<uint32_t>(offset);
            }
            
            // Read tensor offset
            valueType = readValue<uint32_t>(offset);
            if (valueType == GGUF_TYPE_UINT64) {
                tensor.offset = readValue<uint64_t>(offset);
            }
            
            // Calculate tensor size
            size_t elementCount = 1;
            for (uint32_t dim : tensor.shape) {
                elementCount *= dim;
            }
            
            // Calculate size based on data type with comprehensive support
            switch (tensor.dataType) {
                case GGUF_TENSOR_TYPE_F32:
                    tensor.size = elementCount * 4;
                    break;
                case GGUF_TENSOR_TYPE_F16:
                    tensor.size = elementCount * 2;
                    break;
                case GGUF_TENSOR_TYPE_Q4_0:
                case GGUF_TENSOR_TYPE_Q4_1:
                case GGUF_TENSOR_TYPE_Q4_K:
                    tensor.size = elementCount / 2 + elementCount / 32; // 4-bit + scale
                    break;
                case GGUF_TENSOR_TYPE_Q5_0:
                case GGUF_TENSOR_TYPE_Q5_1:
                case GGUF_TENSOR_TYPE_Q5_K:
                    tensor.size = elementCount * 5 / 8 + elementCount / 32; // 5-bit + scale
                    break;
                case GGUF_TENSOR_TYPE_Q8_0:
                case GGUF_TENSOR_TYPE_Q8_1:
                case GGUF_TENSOR_TYPE_Q8_K:
                    tensor.size = elementCount + elementCount / 32; // 8-bit + scale
                    break;
                case GGUF_TENSOR_TYPE_Q2_K:
                case GGUF_TENSOR_TYPE_Q3_K:
                case GGUF_TENSOR_TYPE_Q6_K:
                    tensor.size = elementCount * 3 / 4 + elementCount / 32; // Mixed precision
                    break;
                case GGUF_TENSOR_TYPE_I8:
                    tensor.size = elementCount;
                    break;
                case GGUF_TENSOR_TYPE_I16:
                    tensor.size = elementCount * 2;
                    break;
                case GGUF_TENSOR_TYPE_I32:
                    tensor.size = elementCount * 4;
                    break;
                default:
                    tensor.size = elementCount * 4; // Default to float32
                    break;
            }
            
            tensors_[tensor.name] = tensor;
            LOG_INFO("Parsed tensor: " + tensor.name + " [" + 
                     std::to_string(tensor.shape[0]) + ", " + 
                     std::to_string(tensor.shape[1]) + "]");
        }
        
        LOG_INFO("Tensors parsed successfully - Found " + std::to_string(tensors_.size()) + " tensors");
        return true;
        
    } catch (const std::exception& e) {
        lastError_ = "Exception during tensor parsing: " + std::string(e.what());
        return false;
    }
}

void GGUFLoader::parseMetadataValue(const std::string& key, const std::string& value) {
    if (key == "general.name") {
        metadata_.modelName = value;
    } else if (key == "general.family") {
        metadata_.modelFamily = value;
    }
}

void GGUFLoader::parseMetadataValue(const std::string& key, uint32_t value) {
    if (key == "llama.context_length") {
        metadata_.contextLength = value;
    } else if (key == "llama.embedding_length") {
        metadata_.embeddingLength = value;
    } else if (key == "llama.block_count") {
        metadata_.numLayers = value;
    } else if (key == "llama.attention.head_count") {
        metadata_.numHeads = value;
    } else if (key == "llama.attention.head_count_kv") {
        metadata_.numKVHeads = value;
    } else if (key == "tokenizer.ggml.model") {
        metadata_.vocabSize = value;
    }
}

void GGUFLoader::parseMetadataValue(const std::string& key, uint64_t value) {
    if (key == "llama.context_length") {
        metadata_.contextLength = static_cast<uint32_t>(value);
    } else if (key == "llama.embedding_length") {
        metadata_.embeddingLength = static_cast<uint32_t>(value);
    } else if (key == "llama.block_count") {
        metadata_.numLayers = static_cast<uint32_t>(value);
    } else if (key == "llama.attention.head_count") {
        metadata_.numHeads = static_cast<uint32_t>(value);
    } else if (key == "llama.attention.head_count_kv") {
        metadata_.numKVHeads = static_cast<uint32_t>(value);
    } else if (key == "tokenizer.ggml.model") {
        metadata_.vocabSize = static_cast<uint32_t>(value);
    }
}

void GGUFLoader::parseMetadataValue(const std::string& key, float value) {
    if (key == "llama.rope.freq_base") {
        metadata_.ropeFreqBase = value;
    } else if (key == "llama.rope.dimension_count") {
        metadata_.ropeDimension = static_cast<uint32_t>(value);
    }
}

void GGUFLoader::parseMetadataValue(const std::string& key, const std::vector<uint32_t>& value) {
    // Handle shape arrays if needed
    LOG_INFO("Parsed array metadata: " + key + " with " + std::to_string(value.size()) + " elements");
}

size_t GGUFLoader::computePayloadSize(uint32_t valueType, size_t& offset) const {
    switch (valueType) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return 8;
        case GGUF_TYPE_STRING: {
            // Read string length
            if (offset + 8 > modelData_.size()) {
                return 0; // Error
            }
            uint64_t stringLength = readValue<uint64_t>(offset);
            return stringLength;
        }
        case GGUF_TYPE_ARRAY: {
            // Read array length and type
            if (offset + 12 > modelData_.size()) {
                return 0; // Error
            }
            uint64_t arrayLength = readValue<uint64_t>(offset);
            uint32_t arrayType = readValue<uint32_t>(offset);
            // Return size per element
            switch (arrayType) {
                case GGUF_TYPE_UINT32:
                case GGUF_TYPE_INT32:
                case GGUF_TYPE_FLOAT32:
                    return 4;
                case GGUF_TYPE_UINT64:
                case GGUF_TYPE_INT64:
                case GGUF_TYPE_FLOAT64:
                    return 8;
                default:
                    return 4; // Default to 4 bytes
            }
        }
        default:
            return 4; // Default to 4 bytes for unknown types
    }
}

bool GGUFLoader::validateTensor(const GGUFTensor& tensor) const {
    if (tensor.name.empty()) {
        return false;
    }
    
    if (tensor.shape.empty()) {
        return false;
    }
    
    if (tensor.offset + tensor.size > modelData_.size()) {
        return false;
    }
    
    return true;
}

template<typename T>
T GGUFLoader::readValue(size_t& offset) const {
    if (offset + sizeof(T) > modelData_.size()) {
        throw std::runtime_error("Read beyond data bounds");
    }
    
    T value;
    memcpy(&value, modelData_.data() + offset, sizeof(T));
    offset += sizeof(T);
    return value;
}

std::string GGUFLoader::readString(size_t& offset, uint64_t length) const {
    if (offset + length > modelData_.size()) {
        throw std::runtime_error("Read beyond data bounds");
    }
    
    // Read the raw bytes and convert to string, handling potential null bytes
    std::string str;
    str.reserve(length);
    for (uint64_t i = 0; i < length; i++) {
        char c = static_cast<char>(modelData_[offset + i]);
        if (c == 0) {
            // Skip null bytes
            continue;
        } else {
            str += c;
        }
    }
    offset += length;
    
    // Debug: Print what we're actually reading
    static int debugCount = 0;
    if (debugCount < 5) {
        LOG_INFO("Read string: '" + str + "' (length: " + std::to_string(length) + ")");
        debugCount++;
    }
    
    return str;
}

} // namespace GGUFEngine 