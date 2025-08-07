#include <metal_stdlib>
using namespace metal;

// SiLU (Swish) activation function
kernel void silu_activation(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const uint& size [[buffer(2)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    half x = input[idx];
    output[idx] = x / (1.0h + exp(-x));
}

// GELU activation function
kernel void gelu_activation(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const uint& size [[buffer(2)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    half x = input[idx];
    half cdf = 0.5h * (1.0h + tanh(sqrt(2.0h / M_PI_H) * (x + 0.044715h * x * x * x)));
    output[idx] = x * cdf;
}

// ReLU activation function
kernel void relu_activation(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const uint& size [[buffer(2)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    half x = input[idx];
    output[idx] = fmax(x, 0.0h);
}

// Tanh activation function
kernel void tanh_activation(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const uint& size [[buffer(2)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    half x = input[idx];
    output[idx] = tanh(x);
}

// Sigmoid activation function
kernel void sigmoid_activation(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const uint& size [[buffer(2)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    half x = input[idx];
    output[idx] = 1.0h / (1.0h + exp(-x));
}

// Softmax activation function
kernel void softmax_activation(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const uint& size [[buffer(2)]],
    device const uint& batch_size [[buffer(3)]],
    device const uint& seq_len [[buffer(4)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    uint batch = idx / seq_len;
    uint seq = idx % seq_len;
    
    // Find max value for numerical stability
    half max_val = -INFINITY;
    for (uint i = 0; i < seq_len; i++) {
        uint global_idx = batch * seq_len + i;
        max_val = fmax(max_val, input[global_idx]);
    }
    
    // Compute exp and sum
    half exp_val = exp(input[idx] - max_val);
    half sum = 0.0h;
    
    for (uint i = 0; i < seq_len; i++) {
        uint global_idx = batch * seq_len + i;
        sum += exp(input[global_idx] - max_val);
    }
    
    output[idx] = exp_val / sum;
} 