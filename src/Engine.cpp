#include "Engine.h"
#include "GGUFLoader.h"
#include "MetalBackend.h"
#include "InferenceSession.h"
#include "../utils/Logger.h"
#include <iostream>
#include <memory>

namespace GGUFEngine {

Engine::Engine() 
    : modelLoaded_(false)
    , gpuEnabled_(true)
    , temperature_(0.7f)
    , topP_(0.9f)
    , maxTokens_(100) {
    LOG_INFO("Initializing GGUFEngine");
}

Engine::~Engine() {
    LOG_INFO("Shutting down GGUFEngine");
}

bool Engine::loadModel(const std::string& modelPath) {
    try {
        LOG_INFO("Loading model: " + modelPath);
        
        // Create GGUF loader
        loader_ = std::make_unique<GGUFLoader>();
        
        // Load the model file
        if (!loader_->loadFromFile(modelPath)) {
            LOG_ERROR("Failed to load model: " + loader_->getLastError());
            return false;
        }
        
        // Validate the model
        if (!loader_->validateModel()) {
            LOG_ERROR("Model validation failed");
            return false;
        }
        
        // Initialize GPU backend if enabled
        if (gpuEnabled_) {
            if (!initializeGPU()) {
                LOG_WARNING("GPU initialization failed, falling back to CPU");
                gpuEnabled_ = false;
            }
        }
        
        // Setup inference session
        setupInferenceSession();
        
        modelLoaded_ = true;
        LOG_INFO("Model loaded successfully");
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception during model loading: " + std::string(e.what()));
        return false;
    }
}

bool Engine::isModelLoaded() const {
    return modelLoaded_;
}

std::string Engine::generate(const std::string& prompt, int maxTokens) {
    if (!modelLoaded_) {
        LOG_ERROR("No model loaded");
        return "Error: No model loaded";
    }
    
    try {
        LOG_INFO("Generating response for prompt: " + prompt);
        
        // For now, return a simple response
        // TODO: Implement actual inference
        std::string response = "This is a placeholder response. The inference engine is not yet fully implemented.";
        
        LOG_INFO("Generation completed");
        return response;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception during generation: " + std::string(e.what()));
        return "Error: " + std::string(e.what());
    }
}

std::string Engine::generateWithContext(const std::vector<std::string>& context, int maxTokens) {
    if (!modelLoaded_) {
        LOG_ERROR("No model loaded");
        return "Error: No model loaded";
    }
    
    try {
        LOG_INFO("Generating response with context");
        
        // For now, return a simple response
        // TODO: Implement actual inference with context
        std::string response = "This is a placeholder response with context. The inference engine is not yet fully implemented.";
        
        LOG_INFO("Generation with context completed");
        return response;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception during generation with context: " + std::string(e.what()));
        return "Error: " + std::string(e.what());
    }
}

void Engine::setTemperature(float temp) {
    temperature_ = temp;
    LOG_INFO("Temperature set to: " + std::to_string(temp));
}

void Engine::setTopP(float topP) {
    topP_ = topP;
    LOG_INFO("Top-P set to: " + std::to_string(topP));
}

void Engine::setMaxTokens(int maxTokens) {
    maxTokens_ = maxTokens;
    LOG_INFO("Max tokens set to: " + std::to_string(maxTokens));
}

void Engine::enableGPU(bool enable) {
    gpuEnabled_ = enable;
    LOG_INFO("GPU " + std::string(enable ? "enabled" : "disabled"));
}

bool Engine::isGPUEnabled() const {
    return gpuEnabled_;
}

void Engine::clearCache() {
    if (session_) {
        session_->clearCache();
        LOG_INFO("Cache cleared");
    }
}

size_t Engine::getMemoryUsage() const {
    // TODO: Implement actual memory usage tracking
    return 0;
}

bool Engine::initializeGPU() {
    try {
        gpuBackend_ = std::make_unique<MetalBackend>();
        
        if (!gpuBackend_->initialize()) {
            LOG_ERROR("Failed to initialize Metal backend: " + gpuBackend_->getLastError());
            return false;
        }
        
        if (!gpuBackend_->loadShaders()) {
            LOG_ERROR("Failed to load Metal shaders: " + gpuBackend_->getLastError());
            return false;
        }
        
        LOG_INFO("GPU backend initialized successfully");
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception during GPU initialization: " + std::string(e.what()));
        return false;
    }
}

void Engine::setupInferenceSession() {
    try {
        session_ = std::make_unique<InferenceSession>();
        
        // Configure session with model metadata
        if (loader_ && loader_->hasMetadata()) {
            const auto& metadata = loader_->getMetadata();
            session_->setModelConfig(metadata.contextLength, metadata.numLayers, metadata.numHeads);
        }
        
        LOG_INFO("Inference session setup completed");
        
    } catch (const std::exception& e) {
        LOG_ERROR("Exception during session setup: " + std::string(e.what()));
    }
}

} // namespace GGUFEngine 