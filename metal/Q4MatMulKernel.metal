#include <metal_stdlib>
using namespace metal;

// Q4_0 block structure
struct Q4_0Block {
    float d;           // delta
    uint8_t qs[32];    // quantized values (4-bit each)
};

// Q4_1 block structure
struct Q4_1Block {
    float d;           // delta
    float m;           // min
    uint8_t qs[32];    // quantized values (4-bit each)
};

// Q4_0 matrix multiplication with dequantization
kernel void q4_0_matmul(
    device const half* A [[buffer(0)]],
    device const Q4_0Block* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    device const uint& M [[buffer(3)]],
    device const uint& N [[buffer(4)]],
    device const uint& K [[buffer(5)]],
    device const uint& lda [[buffer(6)]],
    device const uint& ldb [[buffer(7)]],
    device const uint& ldc [[buffer(8)]],
    uint2 thread_position_in_grid [[thread_position_in_grid]],
    uint2 threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint row = thread_position_in_grid.x;
    uint col = thread_position_in_grid.y;
    
    if (row >= M || col >= N) return;
    
    half sum = 0.0h;
    
    // Process K dimension in blocks of 32 (Q4 block size)
    for (uint k_block = 0; k_block < K; k_block += 32) {
        uint block_idx = (k_block / 32) * (N / 32) + (col / 32);
        uint block_offset = k_block % 32;
        
        const device Q4_0Block& block = B[block_idx];
        float delta = block.d;
        
        // Dequantize and multiply
        for (uint k = 0; k < 32 && k_block + k < K; k++) {
            uint byte_idx = k / 2;
            uint bit_offset = (k % 2) * 4;
            uint8_t quantized = (block.qs[byte_idx] >> bit_offset) & 0x0F;
            
            // Dequantize: value = (quantized - 8) * delta
            float dequantized = (float(quantized) - 8.0f) * delta;
            
            sum += A[row * lda + k_block + k] * half(dequantized);
        }
    }
    
    C[row * ldc + col] = sum;
}

// Q4_1 matrix multiplication with dequantization
kernel void q4_1_matmul(
    device const half* A [[buffer(0)]],
    device const Q4_1Block* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    device const uint& M [[buffer(3)]],
    device const uint& N [[buffer(4)]],
    device const uint& K [[buffer(5)]],
    device const uint& lda [[buffer(6)]],
    device const uint& ldb [[buffer(7)]],
    device const uint& ldc [[buffer(8)]],
    uint2 thread_position_in_grid [[thread_position_in_grid]],
    uint2 threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint row = thread_position_in_grid.x;
    uint col = thread_position_in_grid.y;
    
    if (row >= M || col >= N) return;
    
    half sum = 0.0h;
    
    // Process K dimension in blocks of 32 (Q4 block size)
    for (uint k_block = 0; k_block < K; k_block += 32) {
        uint block_idx = (k_block / 32) * (N / 32) + (col / 32);
        uint block_offset = k_block % 32;
        
        const device Q4_1Block& block = B[block_idx];
        float delta = block.d;
        float min_val = block.m;
        
        // Dequantize and multiply
        for (uint k = 0; k < 32 && k_block + k < K; k++) {
            uint byte_idx = k / 2;
            uint bit_offset = (k % 2) * 4;
            uint8_t quantized = (block.qs[byte_idx] >> bit_offset) & 0x0F;
            
            // Dequantize: value = min + quantized * delta
            float dequantized = min_val + float(quantized) * delta;
            
            sum += A[row * lda + k_block + k] * half(dequantized);
        }
    }
    
    C[row * ldc + col] = sum;
}

// Optimized Q4 matrix multiplication with shared memory
kernel void q4_matmul_optimized(
    device const half* A [[buffer(0)]],
    device const Q4_0Block* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    device const uint& M [[buffer(3)]],
    device const uint& N [[buffer(4)]],
    device const uint& K [[buffer(5)]],
    device const uint& lda [[buffer(6)]],
    device const uint& ldb [[buffer(7)]],
    device const uint& ldc [[buffer(8)]],
    threadgroup half* shared_A [[threadgroup(0)]],
    threadgroup float* shared_B [[threadgroup(1)]],
    uint2 thread_position_in_grid [[thread_position_in_grid]],
    uint2 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint2 threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint row = thread_position_in_grid.x;
    uint col = thread_position_in_grid.y;
    uint local_row = thread_position_in_threadgroup.x;
    uint local_col = thread_position_in_threadgroup.y;
    
    if (row >= M || col >= N) return;
    
    const uint TILE_SIZE = 32;
    half sum = 0.0h;
    
    for (uint tile = 0; tile < K; tile += TILE_SIZE) {
        // Load A tile into shared memory
        if (row < M && tile + local_col < K) {
            shared_A[local_row * TILE_SIZE + local_col] = A[row * lda + tile + local_col];
        } else {
            shared_A[local_row * TILE_SIZE + local_col] = 0.0h;
        }
        
        // Load and dequantize B tile into shared memory
        if (col < N && tile + local_row < K) {
            uint block_idx = (tile / 32) * (N / 32) + (col / 32);
            uint k_in_block = local_row;
            
            const device Q4_0Block& block = B[block_idx];
            float delta = block.d;
            
            uint byte_idx = k_in_block / 2;
            uint bit_offset = (k_in_block % 2) * 4;
            uint8_t quantized = (block.qs[byte_idx] >> bit_offset) & 0x0F;
            
            float dequantized = (float(quantized) - 8.0f) * delta;
            shared_B[local_row * TILE_SIZE + local_col] = dequantized;
        } else {
            shared_B[local_row * TILE_SIZE + local_col] = 0.0f;
        }
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        // Compute partial sum
        for (uint k = 0; k < TILE_SIZE && tile + k < K; k++) {
            sum += shared_A[local_row * TILE_SIZE + k] * half(shared_B[k * TILE_SIZE + local_col]);
        }
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    C[row * ldc + col] = sum;
} 