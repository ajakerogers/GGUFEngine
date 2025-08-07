#pragma once

#include "Tensor.h"

namespace GGUFEngine {

class Layer {
public:
    Layer();
    virtual ~Layer();
    
    virtual void forward(const Tensor& input, Tensor& output);
    virtual void backward(const Tensor& gradOutput, Tensor& gradInput);
};

} // namespace GGUFEngine 