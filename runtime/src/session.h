// One IREE session per llama_context.
//
// Owns the VM instance, HAL driver/device, the .vmfb module, the parameter
// module, and the VM context. Created once from the decode thread and used
// only from there (AGENTS.md 6: one session per context, single-threaded).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "params.h"

struct iree_async_proactor_pool_t;
struct iree_hal_device_t;
struct iree_io_parameter_provider_t;
struct iree_vm_context_t;
struct iree_vm_instance_t;
struct iree_vm_module_t;

namespace llama_iree {

struct SessionOptions {
    std::string config_path;   // llama_iree.json (loaded here)
    std::string module_path;   // model.vmfb
    std::string weights_path;  // model.irpa or a safetensors folder
    std::string device = "local-task";
    // Extra runtime flags, "key=value", forwarded verbatim to the IREE runtime.
    std::vector<std::string> flags;
};

class Session {
public:
    Session() = default;
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Loads the config (from opts.config_path), the weights, the module and
    // builds the VM context.
    bool init(const SessionOptions& opts, std::string* err);

    // Returns the list of HAL driver names compiled into this build, for
    // --iree-list-devices. Empty on failure.
    static std::vector<std::string> list_drivers();

    const ModelConfig& config() const { return cfg_; }
    bool ready() const { return ctx_ != nullptr; }

    // Borrowed handles for eval.cpp.
    iree_vm_context_t* context() const { return ctx_; }
    iree_hal_device_t* device() const { return device_; }
    iree_vm_instance_t* instance() const { return instance_; }
    Params* params() { return params_.get(); }

    // Exports a function by fully-qualified name, e.g. "decode_bs1".
    // Cached by name; returns false when the module lacks it.
    bool lookup_function(const std::string& name, std::string* err);
    bool has_function(const std::string& name) const;

    // The largest exported decode batch size, or 0 when unknown.
    int32_t max_decode_bs() const { return max_decode_bs_; }

private:
    ModelConfig cfg_;
    std::unique_ptr<Params> params_;
    iree_vm_instance_t* instance_ = nullptr;
    iree_hal_device_t* device_ = nullptr;
    iree_vm_module_t* module_ = nullptr;
    iree_vm_context_t* ctx_ = nullptr;
    iree_async_proactor_pool_t* proactor_pool_ = nullptr;
    int32_t max_decode_bs_ = 0;
};

}  // namespace llama_iree