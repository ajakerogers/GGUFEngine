# GGUF Models Directory

This directory contains GGUF format model files for testing and benchmarking the GGUFEngine.

## Recommended Models for Testing

### Small Models (for initial testing)
- **phi-2-q4_0.gguf**: Microsoft Phi-2 model, ~1.3GB
- **tinyllama-q4_0.gguf**: TinyLlama model, ~1.1GB
- **llama-2-7b-chat-q4_0.gguf**: LLaMA-2 7B Chat model, ~3.8GB

### Medium Models (for performance testing)
- **llama-2-13b-chat-q4_0.gguf**: LLaMA-2 13B Chat model, ~6.8GB
- **mistral-7b-instruct-q4_0.gguf**: Mistral 7B Instruct model, ~3.8GB

### Large Models (for stress testing)
- **llama-2-30b-chat-q4_0.gguf**: LLaMA-2 30B Chat model, ~16GB
- **llama-2-70b-chat-q4_0.gguf**: LLaMA-2 70B Chat model, ~35GB

## Download Sources

### Hugging Face
- [TheBloke/phi-2-GGUF](https://huggingface.co/TheBloke/phi-2-GGUF)
- [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF)
- [TheBloke/Llama-2-7B-Chat-GGUF](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF)

### Direct Downloads
```bash
# Download phi-2 model
wget https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_0.gguf -O phi-2-q4_0.gguf

# Download TinyLlama model
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf -O tinyllama-q4_0.gguf

# Download LLaMA-2 7B Chat model
wget https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_0.gguf -O llama-2-7b-chat-q4_0.gguf
```

## Model Specifications

### phi-2-q4_0.gguf
- **Architecture**: Microsoft Phi-2
- **Parameters**: 2.7B
- **Context Length**: 2048
- **Quantization**: Q4_0
- **Size**: ~1.3GB
- **Use Case**: Fast testing, development

### tinyllama-q4_0.gguf
- **Architecture**: TinyLlama
- **Parameters**: 1.1B
- **Context Length**: 2048
- **Quantization**: Q4_0
- **Size**: ~1.1GB
- **Use Case**: Fast testing, development

### llama-2-7b-chat-q4_0.gguf
- **Architecture**: LLaMA-2
- **Parameters**: 7B
- **Context Length**: 4096
- **Quantization**: Q4_0
- **Size**: ~3.8GB
- **Use Case**: Performance testing, benchmarking

## Testing Commands

### Basic Inference Test
```bash
# Test with phi-2 model
./build/gguf_engine models/phi-2-q4_0.gguf "Hello, how are you?"

# Test with TinyLlama model
./build/gguf_engine models/tinyllama-q4_0.gguf "What is the capital of France?"

# Test with LLaMA-2 model
./build/gguf_engine models/llama-2-7b-chat-q4_0.gguf "Explain quantum computing"
```

### Performance Benchmarking
```bash
# Run benchmarks
./build/benchmark_engine models/phi-2-q4_0.gguf
./build/benchmark_engine models/llama-2-7b-chat-q4_0.gguf
```

## Model Validation

Before using a model, validate its integrity:

```bash
# Check file size
ls -lh models/*.gguf

# Verify GGUF header
hexdump -C models/phi-2-q4_0.gguf | head -20

# Test loading
./build/gguf_engine models/phi-2-q4_0.gguf "test" --validate-only
```

## Memory Requirements

### Minimum RAM Requirements
- **phi-2-q4_0.gguf**: 2GB RAM
- **tinyllama-q4_0.gguf**: 2GB RAM
- **llama-2-7b-chat-q4_0.gguf**: 4GB RAM
- **llama-2-13b-chat-q4_0.gguf**: 8GB RAM
- **llama-2-30b-chat-q4_0.gguf**: 16GB RAM
- **llama-2-70b-chat-q4_0.gguf**: 32GB RAM

### GPU Memory Requirements (with Metal acceleration)
- **phi-2-q4_0.gguf**: 1GB VRAM
- **tinyllama-q4_0.gguf**: 1GB VRAM
- **llama-2-7b-chat-q4_0.gguf**: 2GB VRAM
- **llama-2-13b-chat-q4_0.gguf**: 4GB VRAM
- **llama-2-30b-chat-q4_0.gguf**: 8GB VRAM
- **llama-2-70b-chat-q4_0.gguf**: 16GB VRAM

## Notes

- Models are stored in GGUF format for efficient loading
- Q4_0 quantization provides good compression while maintaining accuracy
- Larger models provide better quality but require more memory and computation
- For development and testing, start with smaller models like phi-2 or TinyLlama
- For production use, consider larger models like LLaMA-2 7B or 13B 