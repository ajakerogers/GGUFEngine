#include "Profiler.h"
#include "Logger.h"
#include <chrono>
#include <iostream>

namespace GGUFEngine {

Profiler::Profiler() {
    LOG_INFO("Creating profiler");
}

Profiler::~Profiler() {
    LOG_INFO("Destroying profiler");
}

void Profiler::startTimer(const std::string& name) {
    auto now = std::chrono::high_resolution_clock::now();
    timers_[name] = now;
    LOG_INFO("Started timer: " + name);
}

double Profiler::endTimer(const std::string& name) {
    auto it = timers_.find(name);
    if (it == timers_.end()) {
        LOG_ERROR("Timer not found: " + name);
        return 0.0;
    }
    
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(now - it->second);
    double seconds = duration.count() / 1000000.0;
    
    timers_.erase(it);
    LOG_INFO("Ended timer: " + name + " - " + std::to_string(seconds) + "s");
    return seconds;
}

void Profiler::printStats() const {
    LOG_INFO("Profiler stats:");
    for (const auto& pair : stats_) {
        LOG_INFO("  " + pair.first + ": " + std::to_string(pair.second) + "s");
    }
}

void Profiler::reset() {
    timers_.clear();
    stats_.clear();
    LOG_INFO("Profiler reset");
}

} // namespace GGUFEngine 