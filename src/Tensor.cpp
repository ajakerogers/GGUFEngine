#include "Tensor.h"
#include "../utils/Logger.h"
#include <stdexcept>
#include <cstring>

namespace GGUFEngine {

Tensor::Tensor() 
    : dtype_(DataType::F32)
    , elementCount_(0)
    , byteSize_(0)
    , allocated_(false) {
}

Tensor::Tensor(const std::vector<uint32_t>& shape, DataType dtype)
    : shape_(shape)
    , dtype_(dtype)
    , elementCount_(calculateElementCount())
    , byteSize_(calculateByteSize())
    , allocated_(false) {
}

Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_)
    , dtype_(other.dtype_)
    , elementCount_(other.elementCount_)
    , byteSize_(other.byteSize_)
    , allocated_(false) {
    if (other.allocated_) {
        allocate();
        copyFrom(other);
    }
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_))
    , dtype_(other.dtype_)
    , data_(std::move(other.data_))
    , elementCount_(other.elementCount_)
    , byteSize_(other.byteSize_)
    , allocated_(other.allocated_) {
    other.allocated_ = false;
    other.elementCount_ = 0;
    other.byteSize_ = 0;
}

Tensor::~Tensor() {
    deallocate();
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        deallocate();
        
        shape_ = other.shape_;
        dtype_ = other.dtype_;
        elementCount_ = other.elementCount_;
        byteSize_ = other.byteSize_;
        allocated_ = false;
        
        if (other.allocated_) {
            allocate();
            copyFrom(other);
        }
    }
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        deallocate();
        
        shape_ = std::move(other.shape_);
        dtype_ = other.dtype_;
        data_ = std::move(other.data_);
        elementCount_ = other.elementCount_;
        byteSize_ = other.byteSize_;
        allocated_ = other.allocated_;
        
        other.allocated_ = false;
        other.elementCount_ = 0;
        other.byteSize_ = 0;
    }
    return *this;
}

const std::vector<uint32_t>& Tensor::getShape() const {
    return shape_;
}

uint32_t Tensor::getDim(uint32_t dim) const {
    if (dim >= shape_.size()) {
        return 0;
    }
    return shape_[dim];
}

uint32_t Tensor::getRank() const {
    return static_cast<uint32_t>(shape_.size());
}

size_t Tensor::getElementCount() const {
    return elementCount_;
}

size_t Tensor::getByteSize() const {
    return byteSize_;
}

DataType Tensor::getDataType() const {
    return dtype_;
}

size_t Tensor::getElementSize() const {
    switch (dtype_) {
        case DataType::F32: return 4;
        case DataType::F16: return 2;
        case DataType::Q4_0: return 2; // 4 bits per element, packed
        case DataType::Q4_1: return 2;
        case DataType::Q8_0: return 1;
        case DataType::Q8_1: return 1;
        case DataType::I32: return 4;
        case DataType::I16: return 2;
        case DataType::I8: return 1;
        default: return 4;
    }
}

void Tensor::allocate() {
    if (allocated_) {
        return;
    }
    
    try {
        data_ = std::make_unique<uint8_t[]>(byteSize_);
        allocated_ = true;
        LOG_INFO("Tensor allocated: " + std::to_string(byteSize_) + " bytes");
        
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to allocate tensor: " + std::string(e.what()));
        throw;
    }
}

void Tensor::deallocate() {
    if (allocated_) {
        data_.reset();
        allocated_ = false;
        LOG_INFO("Tensor deallocated");
    }
}

bool Tensor::isAllocated() const {
    return allocated_;
}

void Tensor::reshape(const std::vector<uint32_t>& newShape) {
    size_t newElementCount = 1;
    for (uint32_t dim : newShape) {
        newElementCount *= dim;
    }
    
    if (newElementCount != elementCount_) {
        throw std::runtime_error("Reshape would change element count");
    }
    
    shape_ = newShape;
    LOG_INFO("Tensor reshaped");
}

void Tensor::transpose(const std::vector<uint32_t>& permutation) {
    if (permutation.size() != shape_.size()) {
        throw std::runtime_error("Permutation size doesn't match tensor rank");
    }
    
    std::vector<uint32_t> newShape(shape_.size());
    for (size_t i = 0; i < permutation.size(); i++) {
        newShape[i] = shape_[permutation[i]];
    }
    
    shape_ = newShape;
    LOG_INFO("Tensor transposed");
}

Tensor Tensor::slice(const std::vector<uint32_t>& start, const std::vector<uint32_t>& end) const {
    if (start.size() != shape_.size() || end.size() != shape_.size()) {
        throw std::runtime_error("Slice dimensions don't match tensor rank");
    }
    
    std::vector<uint32_t> newShape;
    for (size_t i = 0; i < shape_.size(); i++) {
        if (start[i] >= end[i] || end[i] > shape_[i]) {
            throw std::runtime_error("Invalid slice indices");
        }
        newShape.push_back(end[i] - start[i]);
    }
    
    Tensor result(newShape, dtype_);
    result.allocate();
    
    // TODO: Implement actual slicing logic
    LOG_INFO("Tensor sliced");
    
    return result;
}

void Tensor::copyFrom(const Tensor& other) {
    if (!allocated_ || !other.allocated_) {
        throw std::runtime_error("Cannot copy unallocated tensor");
    }
    
    if (byteSize_ != other.byteSize_) {
        throw std::runtime_error("Tensor size mismatch");
    }
    
    std::memcpy(data_.get(), other.data_.get(), byteSize_);
    LOG_INFO("Tensor copied");
}

void Tensor::copyTo(Tensor& other) const {
    other.copyFrom(*this);
}

std::string Tensor::toString() const {
    std::string result = "Tensor(";
    
    for (size_t i = 0; i < shape_.size(); i++) {
        if (i > 0) result += ", ";
        result += std::to_string(shape_[i]);
    }
    
    result += ", dtype=";
    switch (dtype_) {
        case DataType::F32: result += "F32"; break;
        case DataType::F16: result += "F16"; break;
        case DataType::Q4_0: result += "Q4_0"; break;
        case DataType::Q4_1: result += "Q4_1"; break;
        case DataType::Q8_0: result += "Q8_0"; break;
        case DataType::Q8_1: result += "Q8_1"; break;
        case DataType::I32: result += "I32"; break;
        case DataType::I16: result += "I16"; break;
        case DataType::I8: result += "I8"; break;
        default: result += "UNKNOWN"; break;
    }
    
    result += ", allocated=" + std::string(allocated_ ? "true" : "false");
    result += ")";
    
    return result;
}

void Tensor::print() const {
    LOG_INFO("Tensor: " + toString());
}

size_t Tensor::calculateElementCount() const {
    size_t count = 1;
    for (uint32_t dim : shape_) {
        count *= dim;
    }
    return count;
}

size_t Tensor::calculateByteSize() const {
    return elementCount_ * getElementSize();
}

size_t Tensor::getStride(uint32_t dim) const {
    if (dim >= shape_.size()) {
        return 0;
    }
    
    size_t stride = 1;
    for (size_t i = dim + 1; i < shape_.size(); i++) {
        stride *= shape_[i];
    }
    return stride;
}

size_t Tensor::getOffset(const std::vector<uint32_t>& indices) const {
    if (indices.size() != shape_.size()) {
        throw std::runtime_error("Index count doesn't match tensor rank");
    }
    
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); i++) {
        if (indices[i] >= shape_[i]) {
            throw std::runtime_error("Index out of bounds");
        }
        offset += indices[i] * getStride(i);
    }
    return offset;
}

} // namespace GGUFEngine 