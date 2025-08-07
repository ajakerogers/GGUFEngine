#include <metal_stdlib>
using namespace metal;

// RMS (Root Mean Square) normalization
kernel void rms_norm(
    device const half* input [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device half* output [[buffer(2)]],
    device const uint& size [[buffer(3)]],
    device const uint& hidden_size [[buffer(4)]],
    device const float& epsilon [[buffer(5)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    uint seq_pos = idx / hidden_size;
    uint hidden_idx = idx % hidden_size;
    
    // Compute RMS for this sequence position
    half sum_squares = 0.0h;
    for (uint i = 0; i < hidden_size; i++) {
        uint global_idx = seq_pos * hidden_size + i;
        half val = input[global_idx];
        sum_squares += val * val;
    }
    
    half rms = sqrt(sum_squares / half(hidden_size) + half(epsilon));
    
    // Normalize and apply weight
    half normalized = input[idx] / rms;
    output[idx] = normalized * weight[hidden_idx];
}

// RMS normalization with bias
kernel void rms_norm_with_bias(
    device const half* input [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* output [[buffer(3)]],
    device const uint& size [[buffer(4)]],
    device const uint& hidden_size [[buffer(5)]],
    device const float& epsilon [[buffer(6)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    uint seq_pos = idx / hidden_size;
    uint hidden_idx = idx % hidden_size;
    
    // Compute RMS for this sequence position
    half sum_squares = 0.0h;
    for (uint i = 0; i < hidden_size; i++) {
        uint global_idx = seq_pos * hidden_size + i;
        half val = input[global_idx];
        sum_squares += val * val;
    }
    
    half rms = sqrt(sum_squares / half(hidden_size) + half(epsilon));
    
    // Normalize and apply weight and bias
    half normalized = input[idx] / rms;
    output[idx] = normalized * weight[hidden_idx] + bias[hidden_idx];
}

// Optimized RMS normalization using shared memory
kernel void rms_norm_optimized(
    device const half* input [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device half* output [[buffer(2)]],
    device const uint& size [[buffer(3)]],
    device const uint& hidden_size [[buffer(4)]],
    device const float& epsilon [[buffer(5)]],
    threadgroup half* shared_rms [[threadgroup(0)]],
    uint thread_position_in_grid [[thread_position_in_grid]],
    uint thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint idx = thread_position_in_grid;
    if (idx >= size) return;
    
    uint seq_pos = idx / hidden_size;
    uint hidden_idx = idx % hidden_size;
    uint local_idx = thread_position_in_threadgroup;
    
    // Compute local sum of squares
    half local_sum = 0.0h;
    for (uint i = local_idx; i < hidden_size; i += threads_per_threadgroup) {
        uint global_idx = seq_pos * hidden_size + i;
        half val = input[global_idx];
        local_sum += val * val;
    }
    
    // Reduce sum across thread group
    shared_rms[local_idx] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Parallel reduction
    for (uint stride = threads_per_threadgroup / 2; stride > 0; stride >>= 1) {
        if (local_idx < stride) {
            shared_rms[local_idx] += shared_rms[local_idx + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    // Compute RMS
    half rms = 0.0h;
    if (local_idx == 0) {
        rms = sqrt(shared_rms[0] / half(hidden_size) + half(epsilon));
    }
    
    // Broadcast RMS to all threads
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_idx == 0) {
        shared_rms[0] = rms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rms = shared_rms[0];
    
    // Normalize and apply weight
    half normalized = input[idx] / rms;
    output[idx] = normalized * weight[hidden_idx];
} 