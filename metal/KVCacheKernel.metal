#include <metal_stdlib>
using namespace metal;

// KV cache update kernel
kernel void kv_cache_update(
    device const half* new_k [[buffer(0)]],
    device const half* new_v [[buffer(1)]],
    device half* k_cache [[buffer(2)]],
    device half* v_cache [[buffer(3)]],
    device const uint& position [[buffer(4)]],
    device const uint& num_heads [[buffer(5)]],
    device const uint& head_dim [[buffer(6)]],
    device const uint& max_seq_len [[buffer(7)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint cache_size = max_seq_len * num_heads * head_dim;
    if (idx >= cache_size) return;
    
    // Calculate indices
    uint seq_pos = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    // Only update the current position
    if (seq_pos == position) {
        uint new_idx = head_idx * head_dim + dim_idx;
        k_cache[idx] = new_k[new_idx];
        v_cache[idx] = new_v[new_idx];
    }
}

// KV cache update with attention mask
kernel void kv_cache_update_masked(
    device const half* new_k [[buffer(0)]],
    device const half* new_v [[buffer(1)]],
    device half* k_cache [[buffer(2)]],
    device half* v_cache [[buffer(3)]],
    device const uint* attention_mask [[buffer(4)]],
    device const uint& position [[buffer(5)]],
    device const uint& num_heads [[buffer(6)]],
    device const uint& head_dim [[buffer(7)]],
    device const uint& max_seq_len [[buffer(8)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint cache_size = max_seq_len * num_heads * head_dim;
    if (idx >= cache_size) return;
    
    // Calculate indices
    uint seq_pos = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    // Only update if position is not masked
    if (seq_pos == position && attention_mask[seq_pos] != 0) {
        uint new_idx = head_idx * head_dim + dim_idx;
        k_cache[idx] = new_k[new_idx];
        v_cache[idx] = new_v[new_idx];
    }
}

// KV cache clear kernel
kernel void kv_cache_clear(
    device half* k_cache [[buffer(0)]],
    device half* v_cache [[buffer(1)]],
    device const uint& max_seq_len [[buffer(2)]],
    device const uint& num_heads [[buffer(3)]],
    device const uint& head_dim [[buffer(4)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint cache_size = max_seq_len * num_heads * head_dim;
    if (idx >= cache_size) return;
    
    k_cache[idx] = 0.0h;
    v_cache[idx] = 0.0h;
}

// KV cache copy kernel (for sliding window attention)
kernel void kv_cache_copy(
    device const half* src_k_cache [[buffer(0)]],
    device const half* src_v_cache [[buffer(1)]],
    device half* dst_k_cache [[buffer(2)]],
    device half* dst_v_cache [[buffer(3)]],
    device const uint& src_start [[buffer(4)]],
    device const uint& dst_start [[buffer(5)]],
    device const uint& copy_length [[buffer(6)]],
    device const uint& num_heads [[buffer(7)]],
    device const uint& head_dim [[buffer(8)]],
    device const uint& max_seq_len [[buffer(9)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = copy_length * num_heads * head_dim;
    if (idx >= total_size) return;
    
    // Calculate indices
    uint seq_offset = idx / (num_heads * head_dim);
    uint head_idx = (idx / head_dim) % num_heads;
    uint dim_idx = idx % head_dim;
    
    uint src_seq = src_start + seq_offset;
    uint dst_seq = dst_start + seq_offset;
    
    if (src_seq < max_seq_len && dst_seq < max_seq_len) {
        uint src_idx = src_seq * num_heads * head_dim + head_idx * head_dim + dim_idx;
        uint dst_idx = dst_seq * num_heads * head_dim + head_idx * head_dim + dim_idx;
        
        dst_k_cache[dst_idx] = src_k_cache[src_idx];
        dst_v_cache[dst_idx] = src_v_cache[src_idx];
    }
}

// KV cache attention computation
kernel void kv_cache_attention(
    device const half* queries [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device half* attention_output [[buffer(3)]],
    device const uint& current_pos [[buffer(4)]],
    device const uint& num_heads [[buffer(5)]],
    device const uint& head_dim [[buffer(6)]],
    device const uint& max_seq_len [[buffer(7)]],
    device const float& scale [[buffer(8)]],
    uint thread_position_in_grid [[thread_position_in_grid]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = num_heads * head_dim;
    if (idx >= total_size) return;
    
    uint head_idx = idx / head_dim;
    uint dim_idx = idx % head_dim;
    
    // Compute attention scores
    half attention_sum = 0.0h;
    half weighted_sum = 0.0h;
    
    for (uint seq_pos = 0; seq_pos <= current_pos; seq_pos++) {
        uint cache_idx = seq_pos * num_heads * head_dim + head_idx * head_dim + dim_idx;
        uint query_idx = head_idx * head_dim + dim_idx;
        
        half query_val = queries[query_idx];
        half key_val = k_cache[cache_idx];
        half value_val = v_cache[cache_idx];
        
        // Compute attention score
        half score = query_val * key_val * half(scale);
        
        // Apply softmax (simplified)
        half exp_score = exp(score);
        attention_sum += exp_score;
        weighted_sum += exp_score * value_val;
    }
    
    // Normalize
    if (attention_sum > 0.0h) {
        attention_output[idx] = weighted_sum / attention_sum;
    } else {
        attention_output[idx] = 0.0h;
    }
}

// Optimized KV cache with shared memory
kernel void kv_cache_attention_optimized(
    device const half* queries [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device half* attention_output [[buffer(3)]],
    device const uint& current_pos [[buffer(4)]],
    device const uint& num_heads [[buffer(5)]],
    device const uint& head_dim [[buffer(6)]],
    device const uint& max_seq_len [[buffer(7)]],
    device const float& scale [[buffer(8)]],
    threadgroup half* shared_scores [[threadgroup(0)]],
    uint thread_position_in_grid [[thread_position_in_grid]],
    uint thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint idx = thread_position_in_grid;
    uint total_size = num_heads * head_dim;
    if (idx >= total_size) return;
    
    uint head_idx = idx / head_dim;
    uint dim_idx = idx % head_dim;
    uint local_idx = thread_position_in_threadgroup;
    
    // Compute attention scores using shared memory
    half max_score = -INFINITY;
    half attention_sum = 0.0h;
    half weighted_sum = 0.0h;
    
    // Find max score for numerical stability
    for (uint seq_pos = 0; seq_pos <= current_pos; seq_pos++) {
        uint cache_idx = seq_pos * num_heads * head_dim + head_idx * head_dim + dim_idx;
        uint query_idx = head_idx * head_dim + dim_idx;
        
        half query_val = queries[query_idx];
        half key_val = k_cache[cache_idx];
        
        half score = query_val * key_val * half(scale);
        max_score = fmax(max_score, score);
    }
    
    // Compute softmax
    for (uint seq_pos = 0; seq_pos <= current_pos; seq_pos++) {
        uint cache_idx = seq_pos * num_heads * head_dim + head_idx * head_dim + dim_idx;
        uint query_idx = head_idx * head_dim + dim_idx;
        
        half query_val = queries[query_idx];
        half key_val = k_cache[cache_idx];
        half value_val = v_cache[cache_idx];
        
        half score = query_val * key_val * half(scale);
        half exp_score = exp(score - max_score);
        
        attention_sum += exp_score;
        weighted_sum += exp_score * value_val;
    }
    
    // Store result
    if (attention_sum > 0.0h) {
        attention_output[idx] = weighted_sum / attention_sum;
    } else {
        attention_output[idx] = 0.0h;
    }
} 