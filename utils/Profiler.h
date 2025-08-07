#pragma once

#include <string>
#include <map>
#include <chrono>

namespace GGUFEngine {

class Profiler {
public:
    Profiler();
    ~Profiler();
    
    void startTimer(const std::string& name);
    double endTimer(const std::string& name);
    void printStats() const;
    void reset();

private:
    std::map<std::string, std::chrono::high_resolution_clock::time_point> timers_;
    std::map<std::string, double> stats_;
};

} // namespace GGUFEngine 