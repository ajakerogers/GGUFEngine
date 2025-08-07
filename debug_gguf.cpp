#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>

void printHex(const std::vector<uint8_t>& data, size_t start, size_t length) {
    for (size_t i = start; i < start + length && i < data.size(); i++) {
        std::cout << std::hex << std::setw(2) << std::setfill('0') 
                  << static_cast<int>(data[i]) << " ";
        if ((i - start + 1) % 16 == 0) std::cout << std::endl;
    }
    std::cout << std::dec << std::endl;
}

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
    
    std::cout << "=== GGUF File Debug ===" << std::endl;
    std::cout << "File size: " << fileSize << " bytes" << std::endl;
    
    // Print first 64 bytes
    std::cout << "\nFirst 64 bytes:" << std::endl;
    printHex(data, 0, 64);
    
    // Read and display header
    if (data.size() >= 12) {
        uint32_t magic = *reinterpret_cast<const uint32_t*>(data.data());
        uint32_t version = *reinterpret_cast<const uint32_t*>(data.data() + 4);
        uint64_t tensorCount = *reinterpret_cast<const uint64_t*>(data.data() + 8);
        
        std::cout << "\nHeader:" << std::endl;
        std::cout << "Magic: 0x" << std::hex << magic << std::dec << std::endl;
        std::cout << "Version: " << version << std::endl;
        std::cout << "Tensor count: " << tensorCount << std::endl;
        
        // Print next 64 bytes after header
        std::cout << "\nNext 64 bytes after header:" << std::endl;
        printHex(data, 12, 64);
    }
    
    return 0;
} 