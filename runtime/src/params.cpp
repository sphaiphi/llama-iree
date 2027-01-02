#include "params.h"

#include <sys/stat.h>

#include <algorithm>
#include <filesystem>

#include "iree/base/api.h"
#include "iree/io/file_handle.h"
#include "iree/io/formats/parser_registry.h"
#include "iree/io/parameter_index.h"
#include "iree/io/parameter_index_provider.h"
#include "iree/modules/io/parameters/module.h"
#include "iree/vm/api.h"

#include "log.h"

namespace llama_iree {
namespace {

bool is_directory(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) {
        return false;
    }
    return S_ISDIR(st.st_mode);
}

std::vector<std::string> list_safetensors(const std::string& dir) {
    std::vector<std::string> out;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        if (entry.path().extension() == ".safetensors") {
            out.push_back(entry.path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

Params::~Params() {
    if (module_ != nullptr) {
        iree_vm_module_release(module_);
    }
    if (provider_ != nullptr) {
        iree_io_parameter_provider_release(provider_);
    }
    if (index_ != nullptr) {
        iree_io_parameter_index_release(index_);
    }
}

bool Params::load(const std::string& path, std::string* err) {
    if (is_directory(path)) {
        const std::vector<std::string> shards = list_safetensors(path);
        if (shards.empty()) {
            *err = "params: no .safetensors files in " + path;
            return false;
        }
        log_info("params: " + std::to_string(shards.size()) +
                 " safetensors shard(s) in " + path);
    } else if (!std::filesystem::exists(path)) {
        *err = "params: " + path + " does not exist";
        return false;
    }

    if (!iree_status_is_ok(iree_io_parameter_index_create(
            iree_allocator_system(), &index_))) {
        *err = "params: cannot create parameter index";
        return false;
    }

    // A single file (typically model.irpa) is parsed by the registered format
    // parsers; a directory is parsed shard by shard.
    std::vector<std::string> files;
    if (is_directory(path)) {
        files = list_safetensors(path);
    } else {
        files.push_back(path);
    }

    for (const std::string& file : files) {
        iree_io_file_handle_t* handle = nullptr;
        iree_status_t s = iree_io_file_handle_open(
            static_cast<iree_io_file_mode_t>(IREE_IO_FILE_MODE_READ),
            iree_make_cstring_view(file.c_str()), iree_allocator_system(),
            &handle);
        if (!iree_status_is_ok(s)) {
            iree_status_free(s);
            *err = "params: cannot open " + file;
            return false;
        }
        s = iree_io_parse_file_index(iree_make_cstring_view(file.c_str()), handle,
                                     index_, iree_allocator_system());
        iree_io_file_handle_release(handle);
        if (!iree_status_is_ok(s)) {
            iree_status_free(s);
            *err = "params: cannot parse parameter index in " + file;
            return false;
        }
    }

    count_ = iree_io_parameter_index_count(index_);
    if (count_ == 0) {
        *err = "params: " + path + " holds no parameters";
        return false;
    }

    for (iree_host_size_t i = 0; i < count_; ++i) {
        const iree_io_parameter_index_entry_t* entry = nullptr;
        if (!iree_status_is_ok(
                iree_io_parameter_index_get(index_, i, &entry))) {
            continue;
        }
        total_bytes_ += static_cast<size_t>(entry->length);
    }

    // Scope "" == the anonymous global scope: matches the unscoped
    // #flow.parameter.named references the graph emits (exporter writes
    // weights with no scope prefix) and what iree-run-module's
    // --parameters=<file> flag registers.
    if (!iree_status_is_ok(iree_io_parameter_index_provider_create(
            iree_make_cstring_view(""), index_,
            IREE_IO_PARAMETER_INDEX_PROVIDER_DEFAULT_MAX_CONCURRENT_OPERATIONS,
            iree_allocator_system(), &provider_))) {
        *err = "params: cannot create parameter provider";
        return false;
    }

    path_ = path;
    log_info("params: " + std::to_string(count_) + " parameters, " +
             std::to_string(total_bytes_ / (1024 * 1024)) + " MiB from " + path);
    return true;
}

bool Params::build_module(const std::string& scope, iree_vm_instance_t* instance,
                          std::string* err) {
    if (provider_ == nullptr) {
        *err = "params: load() must succeed before build_module()";
        return false;
    }
    iree_io_parameter_provider_t* providers[1] = {provider_};
    if (!iree_status_is_ok(iree_io_parameters_module_create(
            instance, 1, providers, iree_allocator_system(), &module_))) {
        *err = "params: cannot create the io.parameters module (scope '" + scope + "')";
        return false;
    }
    return true;
}

bool Params::alias_tied_embeddings(const ModelConfig& cfg,
                                   std::string* err) {
    if (!cfg.tied_embeddings || index_ == nullptr) {
        return true;
    }
    const iree_io_parameter_index_entry_t* lm = nullptr;
    if (iree_status_is_ok(iree_io_parameter_index_lookup(
            index_, iree_make_cstring_view("lm_head.weight"), &lm))) {
        return true;  // already present
    }
    const iree_io_parameter_index_entry_t* emb = nullptr;
    if (!iree_status_is_ok(iree_io_parameter_index_lookup(
            index_, iree_make_cstring_view("model.embed_tokens.weight"),
            &emb))) {
        *err = "params: tied embeddings but no model.embed_tokens.weight";
        return false;
    }
    if (emb->type != IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE) {
        *err = "params: cannot alias non-file-backed embed_tokens.weight";
        return false;
    }
    iree_io_parameter_index_entry_t alias = *emb;
    alias.key = iree_make_cstring_view("lm_head.weight");
    if (!iree_status_is_ok(
            iree_io_parameter_index_add(index_, &alias))) {
        *err = "params: cannot add the tied lm_head.weight alias";
        return false;
    }
    log_info("params: aliased lm_head.weight to model.embed_tokens.weight");
    return true;
}

bool Params::check_names(const ModelConfig& cfg, std::string* err) const {
    if (index_ == nullptr) {
        *err = "params: nothing loaded";
        return false;
    }
    if (cfg.params.empty()) {
        return true;  // no manifest to check against
    }
    for (const auto& kv : cfg.params) {
        const std::string& name = kv.first;
        const iree_io_parameter_index_entry_t* entry = nullptr;
        if (!iree_status_is_ok(iree_io_parameter_index_lookup(
                index_, iree_make_cstring_view(name.c_str()), &entry))) {
            *err = "params: '" + name +
                   "' is in llama_iree.json but missing from " + path_ +
                   "; re-export the model";
            return false;
        }
    }
    return true;
}

}  // namespace llama_iree