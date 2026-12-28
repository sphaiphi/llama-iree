#include "log.h"

#include <mutex>

namespace llama_iree {
namespace {

struct Sink {
    llama_iree_log_fn fn = nullptr;
    void* user_data = nullptr;
};

// A plain struct plus a mutex rather than std::atomic<Sink>: a two-pointer
// atomic is 16 bytes on x86-64, which needs __atomic_load_16/__atomic_store_16
// from libatomic (not linked by default). Logging is off the hot path, so the
// lock costs nothing measurable and keeps the link line clean.
Sink g_sink{};
std::mutex g_sink_mutex;

}  // namespace

void log_set_sink(llama_iree_log_fn fn, void* user_data) {
    std::lock_guard<std::mutex> lock(g_sink_mutex);
    g_sink = Sink{fn, user_data};
}

void log_write(LogLevel level, const std::string& msg) {
    Sink sink;
    {
        std::lock_guard<std::mutex> lock(g_sink_mutex);
        sink = g_sink;
    }
    if (sink.fn == nullptr) {
        return;
    }
    sink.fn(sink.user_data, static_cast<int>(level), msg.c_str());
}

}  // namespace llama_iree