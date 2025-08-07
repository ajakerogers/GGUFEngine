#include "Logger.h"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace GGUFEngine {

Logger::Logger() : logLevel_(LogLevel::INFO) {
    // Initialize with default settings
}

Logger::~Logger() {
    // Cleanup if needed
}

void Logger::setLogLevel(LogLevel level) {
    logLevel_ = level;
}

LogLevel Logger::getLogLevel() const {
    return logLevel_;
}

void Logger::log(LogLevel level, const std::string& message, const std::string& file, int line) {
    if (level < logLevel_) return;
    
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
    ss << '.' << std::setfill('0') << std::setw(3) << ms.count();
    
    std::string levelStr;
    switch (level) {
        case LogLevel::DEBUG: levelStr = "DEBUG"; break;
        case LogLevel::INFO: levelStr = "INFO"; break;
        case LogLevel::WARNING: levelStr = "WARN"; break;
        case LogLevel::ERROR: levelStr = "ERROR"; break;
        case LogLevel::FATAL: levelStr = "FATAL"; break;
    }
    
    std::string location = file + ":" + std::to_string(line);
    
    std::lock_guard<std::mutex> lock(mutex_);
    std::cout << "[" << ss.str() << "] [" << levelStr << "] [" << location << "] " << message << std::endl;
}

void Logger::debug(const std::string& message, const std::string& file, int line) {
    log(LogLevel::DEBUG, message, file, line);
}

void Logger::info(const std::string& message, const std::string& file, int line) {
    log(LogLevel::INFO, message, file, line);
}

void Logger::warning(const std::string& message, const std::string& file, int line) {
    log(LogLevel::WARNING, message, file, line);
}

void Logger::error(const std::string& message, const std::string& file, int line) {
    log(LogLevel::ERROR, message, file, line);
}

void Logger::fatal(const std::string& message, const std::string& file, int line) {
    log(LogLevel::FATAL, message, file, line);
}

// Global logger instance
static Logger g_logger;

Logger& getLogger() {
    return g_logger;
}

} // namespace GGUFEngine 