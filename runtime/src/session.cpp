#include "session.h"

#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include <algorithm>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/base/threading/numa.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/init.h"
#include "iree/io/file_contents.h"
#include "iree/modules/hal/module.h"
#include "iree/modules/hal/types.h"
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
    if (device_ != nullptr) {
        iree_hal_device_release(device_);
    }
    if (proactor_pool_ != nullptr) {
        iree_async_proactor_pool_release(proactor_pool_);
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

bool Session::init(const SessionOptions& opts, std::string* err) {
    if (!parse_model_config(opts.config_path, &cfg_, err)) {
        return false;
    }

    if (!iree_status_is_ok(iree_vm_instance_create(
            IREE_VM_TYPE_CAPACITY_DEFAULT, iree_allocator_system(),
            &instance_))) {
        *err = "session: cannot create the IREE VM instance";
        return false;
    }
    if (!iree_status_is_ok(iree_hal_module_register_all_types(instance_))) {
        *err = "session: cannot register HAL types on the instance";
        return false;
    }

    // --- device ------------------------------------------------------------
    iree_hal_driver_registry_t* registry = iree_hal_driver_registry_default();
    iree_status_ignore(iree_hal_register_all_available_drivers(registry));

    // Device creation requires a proactor pool (iree_hal_task_device_create
    // asserts on it); the device retains the pool, and Session releases it
    // after the device.
    if (!iree_status_is_ok(iree_async_proactor_pool_create(
            iree_numa_node_count(), /*node_ids=*/nullptr,
            iree_async_proactor_pool_options_default(), iree_allocator_system(),
            &proactor_pool_))) {
        *err = "session: cannot create the proactor pool";
        return false;
    }
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    if (!iree_status_is_ok(iree_hal_create_device(
            registry, iree_make_cstring_view(opts.device.c_str()),
            &create_params, iree_allocator_system(), &device_))) {
        iree_async_proactor_pool_release(proactor_pool_);
        proactor_pool_ = nullptr;
        *err = "session: cannot create a device for '" + opts.device +
               "' (see --iree-list-devices)";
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
    if (!params_->check_names(cfg_, err)) {
        return false;
    }

    // --- modules -----------------------------------------------------------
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

    iree_vm_module_t* params_module = params_->module();
    if (params_module == nullptr) {
        if (!params_->build_module(std::string(), instance_, err)) {
            return false;
        }
        params_module = params_->module();
    }

    iree_hal_device_group_t* group = nullptr;
    iree_async_frontier_tracker_t* tracker = nullptr;
    iree_async_frontier_tracker_options_t tracker_opts =
        iree_async_frontier_tracker_options_default();
    if (!iree_status_is_ok(iree_async_frontier_tracker_create(
            tracker_opts, iree_allocator_system(), &tracker))) {
        *err = "session: cannot create the async frontier tracker";
        return false;
    }
    if (!iree_status_is_ok(iree_hal_device_group_create_from_device(
            device_, tracker, iree_allocator_system(), &group))) {
        iree_async_frontier_tracker_release(tracker);
        *err = "session: cannot build the HAL device group";
        return false;
    }
    iree_async_frontier_tracker_release(tracker);

    iree_vm_module_t* hal_module = nullptr;
    if (!iree_status_is_ok(iree_hal_module_create(
            instance_, iree_hal_module_device_policy_default(), group,
            IREE_HAL_MODULE_FLAG_SYNCHRONOUS,
            iree_hal_module_debug_sink_null(), iree_allocator_system(),
            &hal_module))) {
        iree_hal_device_group_release(group);
        *err = "session: cannot create the HAL module";
        return false;
    }
    iree_hal_device_group_release(group);

    // Order matters: the HAL module must be resolvable from the graph module.
    iree_vm_module_t* modules[3] = {hal_module, params_module, module_};
    if (!iree_status_is_ok(iree_vm_context_create_with_modules(
            instance_, IREE_VM_CONTEXT_FLAG_NONE, 3, modules,
            iree_allocator_system(), &ctx_))) {
        iree_vm_module_release(hal_module);
        *err = "session: cannot create the VM context";
        return false;
    }
    iree_vm_module_release(hal_module);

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