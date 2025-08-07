#pragma once

#include <cstddef>

namespace GGUFEngine {

class MemoryManager {
public:
    MemoryManager();
    ~MemoryManager();
    
    void* allocate(size_t size);
    void deallocate(void* ptr);
    size_t getMemoryUsage() const;
};

} // namespace GGUFEngine 