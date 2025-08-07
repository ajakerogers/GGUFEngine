#pragma once

#include "Tensor.h"
#include <cstdint>

namespace GGUFEngine {

void matMul(const Tensor& A, const Tensor& B, Tensor& C);

void matMulCPU(const float* A, const float* B, float* C, 
               uint32_t M, uint32_t N, uint32_t K,
               uint32_t lda, uint32_t ldb, uint32_t ldc);

} // namespace GGUFEngine 