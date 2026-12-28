// Internal logging for libllama-iree. The runtime never links llama.cpp, so it
// gets its own callback-based logger instead of LLAMA_LOG_*.
#pragma once

#include <string>

#include "llama-iree.h"

namespace llama_iree {

enum LogLevel { LL_ERROR = 0, LL_WARN = 1, LL_INFO = 2, LL_DEBUG = 3 };

// Installs the sink used by log_* below. thread_safe=false means the logger is
// only ever called from the decode thread (the normal case).
void log_set_sink(llama_iree_log_fn fn, void* user_data);

// Appends "\n" to msg. No-op when no sink is installed.
void log_write(LogLevel level, const std::string& msg);

inline void log_error(const std::string& msg) { log_write(LL_ERROR, msg); }
inline void log_warn(const std::string& msg) { log_write(LL_WARN, msg); }
inline void log_info(const std::string& msg) { log_write(LL_INFO, msg); }
inline void log_debug(const std::string& msg) { log_write(LL_DEBUG, msg); }

}  // namespace llama_iree