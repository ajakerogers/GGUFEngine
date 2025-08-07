#pragma once

#include <string>
#include <mutex>

namespace GGUFEngine {

enum class LogLevel {
    DEBUG = 0,
    INFO = 1,
    WARNING = 2,
    ERROR = 3,
    FATAL = 4
};

class Logger {
public:
    Logger();
    ~Logger();
    
    void setLogLevel(LogLevel level);
    LogLevel getLogLevel() const;
    
    void log(LogLevel level, const std::string& message, const std::string& file = "", int line = 0);
    
    void debug(const std::string& message, const std::string& file = "", int line = 0);
    void info(const std::string& message, const std::string& file = "", int line = 0);
    void warning(const std::string& message, const std::string& file = "", int line = 0);
    void error(const std::string& message, const std::string& file = "", int line = 0);
    void fatal(const std::string& message, const std::string& file = "", int line = 0);

private:
    LogLevel logLevel_;
    std::mutex mutex_;
};

// Global logger access
Logger& getLogger();

// Convenience macros
#define LOG_DEBUG(msg) GGUFEngine::getLogger().debug(msg, __FILE__, __LINE__)
#define LOG_INFO(msg) GGUFEngine::getLogger().info(msg, __FILE__, __LINE__)
#define LOG_WARNING(msg) GGUFEngine::getLogger().warning(msg, __FILE__, __LINE__)
#define LOG_ERROR(msg) GGUFEngine::getLogger().error(msg, __FILE__, __LINE__)
#define LOG_FATAL(msg) GGUFEngine::getLogger().fatal(msg, __FILE__, __LINE__)

} // namespace GGUFEngine 