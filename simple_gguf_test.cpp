#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <model_path.gguf>" << std::endl;
        return 1;
    }

    std::string modelPath = argv[1];
    std::ifstream file(modelPath, std::ios::binary);
    
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << modelPath << std::endl;
        return 1;
    }
    
    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<uint8_t> data(fileSize);
    file.read(reinterpret_cast<char*>(data.data()), fileSize);
    
    std::cout << "=== Simple GGUF Test ===" << std::endl;
    std::cout << "File size: " << fileSize << " bytes" << std::endl;
    
    // Read header
    if (data.size() < 16) {
        std::cerr << "File too small" << std::endl;
        return 1;
    }
    
    uint32_t magic = *reinterpret_cast<const uint32_t*>(data.data());
    uint32_t version = *reinterpret_cast<const uint32_t*>(data.data() + 4);
    uint64_t tensorCount = *reinterpret_cast<const uint64_t*>(data.data() + 8);
    
    std::cout << "Magic: 0x" << std::hex << magic << std::dec << std::endl;
    std::cout << "Version: " << version << std::endl;
    std::cout << "Tensor count: " << tensorCount << std::endl;
    
    // Parse first metadata entry
    size_t offset = 16;
    
    if (offset + 8 > data.size()) {
        std::cerr << "Not enough data for key length" << std::endl;
        return 1;
    }
    
    uint64_t keyLength = *reinterpret_cast<const uint64_t*>(data.data() + offset);
    std::cout << "Key length: " << keyLength << std::endl;
    offset += 8;
    
    if (offset + keyLength > data.size()) {
        std::cerr << "Key length too large" << std::endl;
        return 1;
    }
    
    std::string key(reinterpret_cast<const char*>(data.data() + offset), keyLength);
    std::cout << "Key: '" << key << "'" << std::endl;
    offset += keyLength;
    
    if (offset + 4 > data.size()) {
        std::cerr << "Not enough data for value type" << std::endl;
        return 1;
    }
    
    uint32_t valueType = *reinterpret_cast<const uint32_t*>(data.data() + offset);
    std::cout << "Value type: " << valueType << std::endl;
    offset += 4;
    
    if (valueType == 8) { // STRING
        if (offset + 8 > data.size()) {
            std::cerr << "Not enough data for string length" << std::endl;
            return 1;
        }
        
        uint64_t valueLength = *reinterpret_cast<const uint64_t*>(data.data() + offset);
        std::cout << "String length: " << valueLength << std::endl;
        offset += 8;
        
        if (offset + valueLength > data.size()) {
            std::cerr << "String length too large" << std::endl;
            return 1;
        }
        
        std::string value(reinterpret_cast<const char*>(data.data() + offset), valueLength);
        std::cout << "Value: '" << value << "'" << std::endl;
        offset += valueLength;
    }
    
    std::cout << "Final offset: " << offset << std::endl;
    
    return 0;
} 