#include "include/GGUFLoader.h"
#include "utils/Logger.h"
#include <iostream>
#include <iomanip>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <model_path.gguf>" << std::endl;
        std::cout << "Example: " << argv[0] << " models/phi-2-q4_0.gguf" << std::endl;
        return 1;
    }

    std::string modelPath = argv[1];
    
    try {
        std::cout << "=== GGUF File Reader Test ===" << std::endl;
        std::cout << "Loading model: " << modelPath << std::endl;
        
        auto loader = std::make_unique<GGUFEngine::GGUFLoader>();
        
        if (!loader->loadFromFile(modelPath)) {
            std::cerr << "Failed to load model: " << loader->getLastError() << std::endl;
            return 1;
        }
        
        std::cout << "\n=== Model Information ===" << std::endl;
        std::cout << "Model size: " << loader->getModelSize() << " bytes (" 
                  << std::fixed << std::setprecision(2) 
                  << loader->getModelSize() / (1024.0 * 1024.0) << " MB)" << std::endl;
        
        if (loader->hasMetadata()) {
            const auto& metadata = loader->getMetadata();
            std::cout << "Model name: " << metadata.modelName << std::endl;
            std::cout << "Model family: " << metadata.modelFamily << std::endl;
            std::cout << "Context length: " << metadata.contextLength << std::endl;
            std::cout << "Embedding length: " << metadata.embeddingLength << std::endl;
            std::cout << "Number of layers: " << metadata.numLayers << std::endl;
            std::cout << "Number of heads: " << metadata.numHeads << std::endl;
            std::cout << "Number of KV heads: " << metadata.numKVHeads << std::endl;
            std::cout << "Vocabulary size: " << metadata.vocabSize << std::endl;
            std::cout << "RoPE frequency base: " << metadata.ropeFreqBase << std::endl;
            std::cout << "RoPE dimension: " << metadata.ropeDimension << std::endl;
        }
        
        std::cout << "\n=== Tensor Information ===" << std::endl;
        auto tensorNames = loader->getTensorNames();
        std::cout << "Number of tensors: " << tensorNames.size() << std::endl;
        
        for (const auto& name : tensorNames) {
            const auto* tensor = loader->getTensor(name);
            if (tensor) {
                std::cout << "Tensor: " << name << std::endl;
                std::cout << "  Shape: [";
                for (size_t i = 0; i < tensor->shape.size(); i++) {
                    if (i > 0) std::cout << ", ";
                    std::cout << tensor->shape[i];
                }
                std::cout << "]" << std::endl;
                std::cout << "  Data type: " << tensor->dataType << std::endl;
                std::cout << "  Size: " << tensor->size << " bytes" << std::endl;
                std::cout << "  Offset: " << tensor->offset << std::endl;
            }
        }
        
        std::cout << "\n=== Validation ===" << std::endl;
        if (loader->validateModel()) {
            std::cout << "✓ Model validation passed" << std::endl;
        } else {
            std::cout << "✗ Model validation failed: " << loader->getLastError() << std::endl;
        }
        
        std::cout << "\n=== Test completed successfully! ===" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
} 