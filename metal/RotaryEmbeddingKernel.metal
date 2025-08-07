#include <metal_stdlib>
using namespace metal;

// Rotary Positional Embedding (RoPE) kernel
kernel void rotary_embedding(
    device half* input [[buffer(0)]],
    device const uint& position [[buffer(1)]],
    device const uint& hidden_size [[buffer(2)]],
    device const uint& num_heads [[buffer(3)]],
    device const uint& head_dim [[buffer(4)]],
    device const float& freq_base [[buffer(5)]],
    device const uint& seq_len [[buffer(6)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = seq_len * num_heads * head_dim;
    if (idx >= total_size) return;
    
    // Calculate indices
    uint seq_pos = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    // Skip if this is not the current position
    if (seq_pos != position) return;
    
    // Calculate frequency
    float freq = freq_base / pow(10000.0f, float(dim_idx) / float(head_dim));
    float angle = float(seq_pos) * freq;
    
    // Apply rotation
    float cos_val = cos(angle);
    float sin_val = sin(angle);
    
    // Get the two values to rotate (real and imaginary parts)
    uint real_idx = idx;
    uint imag_idx = idx + head_dim / 2;
    
    if (imag_idx < total_size) {
        half real_val = input[real_idx];
        half imag_val = input[imag_idx];
        
        // Apply rotation matrix
        input[real_idx] = half(real_val * cos_val - imag_val * sin_val);
        input[imag_idx] = half(real_val * sin_val + imag_val * cos_val);
    }
}

// Optimized RoPE kernel for multiple positions
kernel void rotary_embedding_batch(
    device half* input [[buffer(0)]],
    device const uint& start_position [[buffer(1)]],
    device const uint& end_position [[buffer(2)]],
    device const uint& hidden_size [[buffer(3)]],
    device const uint& num_heads [[buffer(4)]],
    device const uint& head_dim [[buffer(5)]],
    device const float& freq_base [[buffer(6)]],
    device const uint& seq_len [[buffer(7)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = seq_len * num_heads * head_dim;
    if (idx >= total_size) return;
    
    // Calculate indices
    uint seq_pos = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    // Skip if this position is not in the batch
    if (seq_pos < start_position || seq_pos >= end_position) return;
    
    // Calculate frequency
    float freq = freq_base / pow(10000.0f, float(dim_idx) / float(head_dim));
    float angle = float(seq_pos) * freq;
    
    // Apply rotation
    float cos_val = cos(angle);
    float sin_val = sin(angle);
    
    // Get the two values to rotate (real and imaginary parts)
    uint real_idx = idx;
    uint imag_idx = idx + head_dim / 2;
    
    if (imag_idx < total_size) {
        half real_val = input[real_idx];
        half imag_val = input[imag_idx];
        
        // Apply rotation matrix
        input[real_idx] = half(real_val * cos_val - imag_val * sin_val);
        input[imag_idx] = half(real_val * sin_val + imag_val * cos_val);
    }
}

// RoPE kernel with custom frequency scaling
kernel void rotary_embedding_scaled(
    device half* input [[buffer(0)]],
    device const uint& position [[buffer(1)]],
    device const uint& hidden_size [[buffer(2)]],
    device const uint& num_heads [[buffer(3)]],
    device const uint& head_dim [[buffer(4)]],
    device const float& freq_base [[buffer(5)]],
    device const float& freq_scale [[buffer(6)]],
    device const uint& seq_len [[buffer(7)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = seq_len * num_heads * head_dim;
    if (idx >= total_size) return;
    
    // Calculate indices
    uint seq_pos = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    // Skip if this is not the current position
    if (seq_pos != position) return;
    
    // Calculate frequency with scaling
    float freq = freq_base / pow(10000.0f, float(dim_idx) / float(head_dim));
    float angle = float(seq_pos) * freq * freq_scale;
    
    // Apply rotation
    float cos_val = cos(angle);
    float sin_val = sin(angle);
    
    // Get the two values to rotate (real and imaginary parts)
    uint real_idx = idx;
    uint imag_idx = idx + head_dim / 2;
    
    if (imag_idx < total_size) {
        half real_val = input[real_idx];
        half imag_val = input[imag_idx];
        
        // Apply rotation matrix
        input[real_idx] = half(real_val * cos_val - imag_val * sin_val);
        input[imag_idx] = half(real_val * sin_val + imag_val * cos_val);
    }
}

// RoPE kernel for attention queries and keys
kernel void rotary_embedding_qk(
    device half* queries [[buffer(0)]],
    device half* keys [[buffer(1)]],
    device const uint& position [[buffer(2)]],
    device const uint& hidden_size [[buffer(3)]],
    device const uint& num_heads [[buffer(4)]],
    device const uint& head_dim [[buffer(5)]],
    device const float& freq_base [[buffer(6)]],
    device const uint& seq_len [[buffer(7)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = seq_len * num_heads * head_dim;
    if (idx >= total_size) return;
    
    // Calculate indices
    uint seq_pos = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    // Skip if this is not the current position
    if (seq_pos != position) return;
    
    // Calculate frequency
    float freq = freq_base / pow(10000.0f, float(dim_idx) / float(head_dim));
    float angle = float(seq_pos) * freq;
    
    // Apply rotation
    float cos_val = cos(angle);
    float sin_val = sin(angle);
    
    // Get the two values to rotate (real and imaginary parts)
    uint real_idx = idx;
    uint imag_idx = idx + head_dim / 2;
    
    if (imag_idx < total_size) {
        // Apply to queries
        half q_real = queries[real_idx];
        half q_imag = queries[imag_idx];
        queries[real_idx] = half(q_real * cos_val - q_imag * sin_val);
        queries[imag_idx] = half(q_real * sin_val + q_imag * cos_val);
        
        // Apply to keys
        half k_real = keys[real_idx];
        half k_imag = keys[imag_idx];
        keys[real_idx] = half(k_real * cos_val - k_imag * sin_val);
        keys[imag_idx] = half(k_real * sin_val + k_imag * cos_val);
    }
} 