#pragma once

#include <vector>
#include <memory>
#include <cstdint>
#include <string>

namespace GGUFEngine {

enum class DataType {
    F32 = 1,
    F16 = 2,
    Q4_0 = 3,
    Q4_1 = 4,
    Q8_0 = 5,
    Q8_1 = 6,
    I32 = 7,
    I16 = 8,
    I8 = 9
};

class Tensor {
public:
    Tensor();
    Tensor(const std::vector<uint32_t>& shape, DataType dtype);
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    ~Tensor();
    
    // Assignment
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    
    // Shape and size
    const std::vector<uint32_t>& getShape() const;
    uint32_t getDim(uint32_t dim) const;
    uint32_t getRank() const;
    size_t getElementCount() const;
    size_t getByteSize() const;
    
    // Data type
    DataType getDataType() const;
    size_t getElementSize() const;
    
    // Data access
    template<typename T>
    T* getData();
    template<typename T>
    const T* getData() const;
    
    // Memory management
    void allocate();
    void deallocate();
    bool isAllocated() const;
    
    // Operations
    void reshape(const std::vector<uint32_t>& newShape);
    void transpose(const std::vector<uint32_t>& permutation);
    Tensor slice(const std::vector<uint32_t>& start, const std::vector<uint32_t>& end) const;
    
    // Copy operations
    void copyFrom(const Tensor& other);
    void copyTo(Tensor& other) const;
    
    // Utility
    std::string toString() const;
    void print() const;

private:
    std::vector<uint32_t> shape_;
    DataType dtype_;
    std::unique_ptr<uint8_t[]> data_;
    size_t elementCount_;
    size_t byteSize_;
    bool allocated_;
    
    // Helper methods
    size_t calculateElementCount() const;
    size_t calculateByteSize() const;
    size_t getStride(uint32_t dim) const;
    size_t getOffset(const std::vector<uint32_t>& indices) const;
};

// Template implementations
template<typename T>
T* Tensor::getData() {
    return reinterpret_cast<T*>(data_.get());
}

template<typename T>
const T* Tensor::getData() const {
    return reinterpret_cast<const T*>(data_.get());
}

} // namespace GGUFEngine 