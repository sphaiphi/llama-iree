#include "session.h"

#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include <algorithm>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/init.h"
#include "iree/io/file_contents.h"
#include "iree/modules/hal/types.h"
#include "iree/tooling/context_util.h"
#include "iree/vm/api.h"
#include "iree/vm/bytecode/module.h"

#include "log.h"

namespace llama_iree {
namespace {

// Function names are looked up repeatedly (once per step at most, but the
// lookup is a linear scan), so cache them per session.
std::unordered_map<std::string, iree_vm_function_t>& function_cache() {
    static std::unordered_map<std::string, iree_vm_function_t> cache;
    return cache;
}

}  // namespace

Session::~Session() {
    function_cache().clear();
    if (ctx_ != nullptr) {
        iree_vm_context_release(ctx_);
    }
    if (module_ != nullptr) {
        iree_vm_module_release(module_);
    }
    if (device_list_ != nullptr) {
        iree_hal_device_list_free(device_list_);
    }
    if (instance_ != nullptr) {
        iree_vm_instance_release(instance_);
    }
}

std::vector<std::string> Session::list_drivers() {
    std::vector<std::string> out;
    iree_hal_driver_registry_t* registry = iree_hal_driver_registry_default();
    if (registry == nullptr) {
        return out;
    }
    iree_status_ignore(iree_hal_register_all_available_drivers(registry));

    iree_host_size_t n = 0;
    iree_hal_driver_info_t* infos = nullptr;
    if (!iree_status_is_ok(iree_hal_driver_registry_enumerate(
            registry, iree_allocator_system(), &n, &infos))) {
        return out;
    }
    for (iree_host_size_t i = 0; i < n; ++i) {
        out.emplace_back(infos[i].driver_name.data, infos[i].driver_name.size);
    }
    iree_allocator_free(iree_allocator_system(), infos);
    return out;
}

iree_hal_device_t* Session::device() const {
    return device_list_ != nullptr && device_list_->count > 0
               ? device_list_->devices[0]
               : nullptr;
}

bool Session::init(const SessionOptions& opts, std::string* err) {
    if (!parse_model_config(opts.config_path, &cfg_, err)) {
        return false;
    }

    // Instance + type registration exactly like iree-run-module
    // (iree_tooling_create_instance). Hand-rolling this with only
    // hal types registered was part of the dispatch-crash delta.
    if (!iree_status_is_ok(iree_tooling_create_instance(
            iree_allocator_system(), &instance_))) {
        *err = "session: cannot create the IREE VM instance";
        return false;
    }

    // --- weights -----------------------------------------------------------
    const std::string weights =
        opts.weights_path.empty()
            ? config_resolve(cfg_, "model.irpa")
            : opts.weights_path;
    params_ = std::make_unique<Params>();
    if (!params_->load(weights, err)) {
        return false;
    }
    // Tied models: the archive may hold only embed_tokens.weight (native
    // size); alias lm_head.weight to it before the name check.
    if (!params_->alias_tied_embeddings(cfg_, err)) {
        return false;
    }
    if (!params_->check_names(cfg_, err)) {
        return false;
    }

    // --- module ------------------------------------------------------------
    // Load the vmfb exactly like the tooling layer does (mmap + bytecode).
    iree_io_file_contents_t* contents = nullptr;
    if (!iree_status_is_ok(iree_io_file_contents_map(
            iree_make_cstring_view(opts.module_path.c_str()),
            IREE_IO_FILE_ACCESS_READ, iree_allocator_system(), &contents))) {
        *err = "session: cannot map " + opts.module_path;
        return false;
    }
    iree_const_byte_span_t archive{contents->const_buffer.data,
                                   contents->const_buffer.data_length};
    iree_status_t s = iree_vm_bytecode_module_create(
        instance_, IREE_VM_BYTECODE_MODULE_FLAG_NONE, archive,
        iree_io_file_contents_deallocator(contents), iree_allocator_system(),
        &module_);
    if (!iree_status_is_ok(s)) {
        iree_status_free(s);
        *err = "session: cannot load the bytecode module " + opts.module_path;
        return false;
    }

    iree_vm_module_t* params_module =
        params_ != nullptr ? params_->module() : nullptr;
    if (params_module == nullptr && params_ != nullptr) {
        if (!params_->build_module(std::string(), instance_, err)) {
            return false;
        }
        params_module = params_->module();
    }

    // --- context -----------------------------------------------------------
    // Build the context through the tooling layer (the exact code path
    // iree-run-module / tooling-driver use). Our hand-rolled device group /
    // HAL module setup crashed inside JIT'd dispatch kernels; this resolves
    // the hal module (with its own proactor pool, device group and device
    // policy) from the module dependencies. User module order is preserved;
    // the hal module is prepended as a dependency, matching tooling.
    iree_vm_module_t* user_modules[2] = {params_module, module_};
    if (!iree_status_is_ok(iree_tooling_create_context_from_flags(
            instance_, 2, user_modules,
            iree_make_cstring_view(opts.device.c_str()),
            iree_allocator_system(), &ctx_, &device_list_, nullptr,
            /*out_replay_recorder=*/nullptr))) {
        *err = "session: cannot create the VM context for device '" +
               opts.device + "'";
        return false;
    }

    // Decode batch sizes come from the exported functions, not the config: the
    // module is the authority on what it can run.
    max_decode_bs_ = cfg_.max_decode_bs();
    if (max_decode_bs_ <= 0) {
        *err = "session: llama_iree.json lists no decode_bs";
        return false;
    }

    log_info("session: device=" + opts.device + " max_decode_bs=" +
             std::to_string(max_decode_bs_));
    return true;
}

bool Session::has_function(const std::string& name) const {
    return function_cache().count(name) != 0;
}

bool Session::lookup_function(const std::string& name, std::string* err) {
    auto& cache = function_cache();
    auto it = cache.find(name);
    if (it != cache.end()) {
        return true;
    }
    if (ctx_ == nullptr) {
        *err = "session: not initialised";
        return false;
    }
    // iree_vm_context_resolve_function needs the fully-qualified
    // "module.function" name; the compiled module is called "module".
    const std::string qualified = "module." + name;
    iree_vm_function_t fn;
    iree_status_t s = iree_vm_context_resolve_function(
        ctx_, iree_make_cstring_view(qualified.c_str()), &fn);
    if (!iree_status_is_ok(s)) {
        iree_status_free(s);
        *err = "session: the module has no function '" + name + "'";
        return false;
    }
    cache.emplace(name, fn);
    return true;
}

}  // namespace llama_iree