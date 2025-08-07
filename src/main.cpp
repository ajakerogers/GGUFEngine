#include <iostream>
#include <string>
#include <memory>
#include "../include/Engine.h"
#include "../include/GGUFLoader.h"

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <model_path.gguf> [prompt]" << std::endl;
        std::cout << "Example: " << argv[0] << " models/phi-2-q4_0.gguf \"Hello, world!\"" << std::endl;
        return 1;
    }
    
    std::string modelPath = argv[1];
    std::string prompt = (argc > 2) ? argv[2] : "Hello, world!";
    
    try {
        // Initialize the inference engine
        auto engine = std::make_unique<GGUFEngine::Engine>();
        
        // Load the GGUF model
        std::cout << "Loading model: " << modelPath << std::endl;
        if (!engine->loadModel(modelPath)) {
            std::cerr << "Failed to load model: " << modelPath << std::endl;
            return 1;
        }
        
        // Run inference
        std::cout << "Running inference with prompt: " << prompt << std::endl;
        std::string response = engine->generate(prompt, 100); // Generate up to 100 tokens
        
        std::cout << "\nResponse: " << response << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
} 