#include <metal_stdlib>
using namespace metal;

// Matrix multiplication kernel for FP16/FP32
kernel void matmul_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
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
    
    for (uint k = 0; k < K; k++) {
        sum += A[row * lda + k] * B[k * ldb + col];
    }
    
    C[row * ldc + col] = sum;
}

// Matrix multiplication kernel for FP32
kernel void matmul_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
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
    
    float sum = 0.0f;
    
    for (uint k = 0; k < K; k++) {
        sum += A[row * lda + k] * B[k * ldb + col];
    }
    
    C[row * ldc + col] = sum;
}

// Optimized matrix multiplication with shared memory
kernel void matmul_optimized(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    device const uint& M [[buffer(3)]],
    device const uint& N [[buffer(4)]],
    device const uint& K [[buffer(5)]],
    device const uint& lda [[buffer(6)]],
    device const uint& ldb [[buffer(7)]],
    device const uint& ldc [[buffer(8)]],
    threadgroup half* shared_A [[threadgroup(0)]],
    threadgroup half* shared_B [[threadgroup(1)]],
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
        // Load tiles into shared memory
        if (row < M && tile + local_col < K) {
            shared_A[local_row * TILE_SIZE + local_col] = A[row * lda + tile + local_col];
        } else {
            shared_A[local_row * TILE_SIZE + local_col] = 0.0h;
        }
        
        if (col < N && tile + local_row < K) {
            shared_B[local_row * TILE_SIZE + local_col] = B[(tile + local_row) * ldb + col];
        } else {
            shared_B[local_row * TILE_SIZE + local_col] = 0.0h;
        }
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        // Compute partial sum
        for (uint k = 0; k < TILE_SIZE && tile + k < K; k++) {
            sum += shared_A[local_row * TILE_SIZE + k] * shared_B[k * TILE_SIZE + local_col];
        }
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    C[row * ldc + col] = sum;
} 