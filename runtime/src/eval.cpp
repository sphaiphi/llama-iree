#include "eval.h"

#include <cstring>
#include <string>
#include <vector>

#include <cstdlib>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/vm/api.h"

#include "batch_split.h"
#include "log.h"
#include "session.h"

namespace llama_iree {
namespace {

// Builds a 2-D [rows, cols] buffer view from row-major host data. The dtype
// parameter lets one helper serve both call shapes: the cache-style modules
// use i32, the cache-less modules use i64.
bool make_i32_view(iree_hal_allocator_t* allocator, const int32_t* src,
                   iree_host_size_t rows, iree_host_size_t cols,
                   iree_hal_buffer_t** out_buffer,
                   iree_hal_buffer_view_t** out_view) {
    const iree_device_size_t bytes =
        static_cast<iree_device_size_t>(rows * cols * sizeof(int32_t));
    iree_hal_buffer_params_t params{};
    // Match what iree-run-module hands the module (buffer_view_util.c):
    // DEVICE_LOCAL + DEFAULT usage. The dispatch path validates binding
    // memory types, so plain host-only allocations fail with
    // "buffer has HOST_VISIBLE, operation requires DEVICE_VISIBLE".
    params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
    params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
    if (!iree_status_is_ok(iree_hal_allocator_allocate_buffer(
            allocator, params, bytes, out_buffer))) {
        return false;
    }
    iree_hal_buffer_mapping_t mapping{};
    if (!iree_status_is_ok(iree_hal_buffer_map_range(
            *out_buffer, IREE_HAL_MAPPING_MODE_SCOPED,
            IREE_HAL_MEMORY_ACCESS_WRITE, 0, bytes, &mapping))) {
        iree_hal_buffer_release(*out_buffer);
        *out_buffer = nullptr;
        return false;
    }
    std::memcpy(mapping.contents.data, src, bytes);
    iree_hal_buffer_unmap_range(&mapping);

    const iree_hal_dim_t shape[2] = {
        static_cast<iree_hal_dim_t>(rows), static_cast<iree_hal_dim_t>(cols)};
    if (!iree_status_is_ok(iree_hal_buffer_view_create(
            *out_buffer, 2, shape, IREE_HAL_ELEMENT_TYPE_SINT_32,
            IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(),
            out_view))) {
        iree_hal_buffer_release(*out_buffer);
        *out_buffer = nullptr;
        return false;
    }
    return true;
}

// Same as make_i32_view but for 64-bit ids (the cache-less module signature
// takes i64 tensors: ids [bs, S], position_ids [bs, S]).
bool make_i64_view(iree_hal_allocator_t* allocator, const int64_t* src,
                   iree_host_size_t rows, iree_host_size_t cols,
                   iree_hal_buffer_t** out_buffer,
                   iree_hal_buffer_view_t** out_view) {
    const iree_device_size_t bytes =
        static_cast<iree_device_size_t>(rows * cols * sizeof(int64_t));
    iree_hal_buffer_params_t params{};
    // See make_i32_view: dispatch requires DEVICE_VISIBLE-capable bindings.
    params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
    params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
    if (!iree_status_is_ok(iree_hal_allocator_allocate_buffer(
            allocator, params, bytes, out_buffer))) {
        return false;
    }
    iree_hal_buffer_mapping_t mapping{};
    if (!iree_status_is_ok(iree_hal_buffer_map_range(
            *out_buffer, IREE_HAL_MAPPING_MODE_SCOPED,
            IREE_HAL_MEMORY_ACCESS_WRITE, 0, bytes, &mapping))) {
        iree_hal_buffer_release(*out_buffer);
        *out_buffer = nullptr;
        return false;
    }
    std::memcpy(mapping.contents.data, src, bytes);
    iree_hal_buffer_unmap_range(&mapping);

    const iree_hal_dim_t shape[2] = {
        static_cast<iree_hal_dim_t>(rows), static_cast<iree_hal_dim_t>(cols)};
    if (!iree_status_is_ok(iree_hal_buffer_view_create(
            *out_buffer, 2, shape, IREE_HAL_ELEMENT_TYPE_SINT_64,
            IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(),
            out_view))) {
        iree_hal_buffer_release(*out_buffer);
        *out_buffer = nullptr;
        return false;
    }
    return true;
}

// Number of tensor-reference arguments a resolved function expects, or -1.
// The calling-convention string looks like "0rIr_r": inputs before '_',
// each 'r' is one buffer-view ref. Returns -1 when the module lacks the
// function or the signature is unusable.
int64_t count_ref_args(const iree_vm_function_t* fn) {
    const iree_vm_function_signature_t sig = iree_vm_function_signature(fn);
    iree_string_view_t args;
    iree_string_view_t results;
    if (!iree_status_is_ok(iree_vm_function_call_get_cconv_fragments(
            &sig, &args, &results))) {
        return -1;
    }
    int64_t refs = 0;
    for (iree_host_size_t i = 0; i < args.size; ++i) {
        if (args.data[i] == 'r') {
            ++refs;
        }
    }
    return refs;
}

// Reads row |r| of a 1-D-per-row output view into |out| (n floats).
bool read_row(const iree_hal_buffer_view_t* view, iree_host_size_t r,
              std::vector<float>* out) {
    const iree_host_size_t rank = iree_hal_buffer_view_shape_rank(view);
    if (rank < 1) {
        return false;
    }
    const iree_hal_dim_t last = iree_hal_buffer_view_shape_dim(view, rank - 1);
    out->resize(static_cast<size_t>(last));

    iree_hal_buffer_t* buffer = iree_hal_buffer_view_buffer(view);
    if (buffer == nullptr) {
        return false;
    }
    const iree_device_size_t element_size =
        iree_hal_buffer_view_element_size(view);
    const iree_device_size_t row_offset =
        static_cast<iree_device_size_t>(r) * last * element_size;
    const iree_device_size_t row_bytes = last * element_size;

    iree_hal_buffer_mapping_t mapping{};
    if (!iree_status_is_ok(iree_hal_buffer_map_range(
            buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
            row_offset, row_bytes, &mapping))) {
        return false;
    }
    // mapping.contents.data is `uint8_t*`; IREE hands raw bytes, we read floats.
    const float* src =
        static_cast<const float*>(static_cast<const void*>(mapping.contents.data));
    std::memcpy(out->data(), src, row_bytes);
    iree_hal_buffer_unmap_range(&mapping);
    return true;
}

// Retains |view| into |list|, appending it. Returns false when the list is
// unusable. NOTE: iree_vm_list_set_buffer_view_retain does NOT grow the list
// (set-at-index requires i < count, and create() leaves count at 0 even though
// it reserves capacity); the push_* variants resize first. Getting this wrong
// silently invokes the module with zero inputs.
bool push_view(iree_vm_list_t* list, iree_hal_buffer_view_t* view) {
    if (list == nullptr || view == nullptr) {
        return false;
    }
    iree_vm_ref_t ref = iree_vm_ref_null();
    if (!iree_status_is_ok(
            iree_vm_ref_wrap_assign(view, iree_hal_buffer_view_type(), &ref))) {
        return false;
    }
    iree_status_t s = iree_vm_list_push_ref_retain(list, &ref);
    if (!iree_status_is_ok(s)) {
        iree_status_free(s);
        return false;
    }
    return true;
}

}  // namespace

Eval::~Eval() = default;

int32_t Eval::max_decode_bs() const {
    return session_ == nullptr ? 0 : session_->max_decode_bs();
}

bool Eval::uses_cache_signature() const {
    if (session_ == nullptr || !session_->ready()) {
        return false;
    }
    // The cache-less spike exports (ids, position_ids) -> logits, i.e. two
    // ref arguments. The cache-style export carries a slots/scale argument
    // as well, so probing either exported function answers the question.
    iree_vm_function_t fn;
    const char* probes[] = {"prefill_bs1", "decode_bs1"};
    for (const char* name : probes) {
        const std::string qualified = std::string("module.") + name;
        iree_status_t s = iree_vm_context_resolve_function(
            session_->context(),
            iree_make_cstring_view(qualified.c_str()), &fn);
        if (iree_status_is_ok(s)) {
            return count_ref_args(&fn) == 2;
        }
        iree_status_ignore(s);
    }
    return false;
}

int32_t Eval::prefill_bucket(int32_t n) const {
    if (session_ == nullptr) {
        return 0;
    }
    return pick_batch_size(session_->config().prefill_bs(), n);
}

void Eval::free_logits(Logits* l) {
    if (l == nullptr) {
        return;
    }
    delete[] l->data;
    l->data = nullptr;
    l->n_vocab = 0;
}

StepResult Eval::prefill(const int32_t* tokens, const int32_t* positions,
                         const int32_t* slots, int32_t n_rows,
                         int32_t n_tokens) {
    StepResult result;
    if (session_ == nullptr || !session_->ready()) {
        result.error = "eval: no session";
        return result;
    }
    const int32_t bucket = prefill_bucket(n_rows);
    if (bucket < n_rows) {
        result.error = "eval: no prefill_bs bucket covers " +
                       std::to_string(n_rows) + " rows";
        return result;
    }

    std::string err;
    if (!session_->lookup_function("prefill_bs" + std::to_string(bucket), &err)) {
        result.error = err;
        return result;
    }

    const bool cache_sig = uses_cache_signature();

    // Pad the batch to the bucket with row 0; the extra rows are discarded.
    std::vector<int32_t> padded_tokens(static_cast<size_t>(bucket) * n_tokens, 0);
    std::memcpy(padded_tokens.data(), tokens,
                static_cast<size_t>(n_rows) * n_tokens * sizeof(int32_t));
    std::vector<int32_t> padded_slots(static_cast<size_t>(bucket), 0);
    std::memcpy(padded_slots.data(), slots,
                static_cast<size_t>(n_rows) * sizeof(int32_t));

    // Cache-less modules take (ids [bs, S] i64, position_ids [bs, S] i64).
    std::vector<int64_t> padded_ids64;
    std::vector<int64_t> padded_pos64;

    iree_hal_allocator_t* allocator = iree_hal_device_allocator(session_->device());
    iree_hal_buffer_t* tok_buf = nullptr;
    iree_hal_buffer_view_t* tok_view = nullptr;
    iree_hal_buffer_t* pos_buf = nullptr;
    iree_hal_buffer_view_t* pos_view = nullptr;
    iree_hal_buffer_t* slot_buf = nullptr;
    iree_hal_buffer_view_t* slot_view = nullptr;

    auto fail_pre = [&]() {
        if (tok_view) iree_hal_buffer_view_release(tok_view);
        if (tok_buf) iree_hal_buffer_release(tok_buf);
        if (pos_view) iree_hal_buffer_view_release(pos_view);
        if (pos_buf) iree_hal_buffer_release(pos_buf);
        if (slot_view) iree_hal_buffer_view_release(slot_view);
        if (slot_buf) iree_hal_buffer_release(slot_buf);
        result.error = "eval: cannot allocate the prefill input buffers";
        return result;
    };

    if (cache_sig) {
        padded_ids64.resize(static_cast<size_t>(bucket) * n_tokens, 0);
        for (int32_t r = 0; r < n_rows; ++r) {
            // Widen int32 -> int64 element by element. A memcpy of the int32
            // row into the int64 buffer would leave every other i64 slot's
            // high half as stack garbage (the kernel then indexes weights with
            // garbage row indices and faults).
            for (int32_t t = 0; t < n_tokens; ++t) {
                padded_ids64[static_cast<size_t>(r) * n_tokens + t] =
                    tokens[static_cast<size_t>(r) * n_tokens + t];
            }
        }
        // positions[] is shared by all rows in one prefill call (same token
        // count); broadcast it per row, like the module's [bs, S] shape wants.
        padded_pos64.resize(static_cast<size_t>(bucket) * n_tokens, 0);
        for (int32_t r = 0; r < n_rows; ++r) {
            for (int32_t t = 0; t < n_tokens; ++t) {
                padded_pos64[static_cast<size_t>(r) * n_tokens + t] =
                    positions[t];
            }
        }
        if (!make_i64_view(allocator, padded_ids64.data(), bucket, n_tokens,
                           &tok_buf, &tok_view) ||
            !make_i64_view(allocator, padded_pos64.data(), bucket, n_tokens,
                           &pos_buf, &pos_view)) {
            return fail_pre();
        }
    } else {
        if (!make_i32_view(allocator, padded_tokens.data(), bucket, n_tokens,
                           &tok_buf, &tok_view)) {
            result.error = "eval: cannot allocate the prefill input buffer";
            return result;
        }
        if (!make_i32_view(allocator, positions, 1, n_tokens, &pos_buf, &pos_view)) {
            iree_hal_buffer_view_release(tok_view);
            iree_hal_buffer_release(tok_buf);
            result.error = "eval: cannot allocate the position buffer";
            return result;
        }
        if (!make_i32_view(allocator, padded_slots.data(), bucket, 1, &slot_buf,
                           &slot_view)) {
            iree_hal_buffer_view_release(tok_view);
            iree_hal_buffer_release(tok_buf);
            iree_hal_buffer_view_release(pos_view);
            iree_hal_buffer_release(pos_buf);
            result.error = "eval: cannot allocate the slot buffer";
            return result;
        }
    }

    iree_vm_list_t* inputs = nullptr;
    iree_vm_list_t* outputs = nullptr;
    const iree_vm_type_def_t any = iree_vm_make_undefined_type_def();
    iree_vm_list_create(any, 8, iree_allocator_system(), &inputs);
    iree_vm_list_create(any, 4, iree_allocator_system(), &outputs);
    push_view(inputs, tok_view);
    push_view(inputs, pos_view);
    if (!cache_sig) {
        push_view(inputs, slot_view);
    }

    iree_vm_function_t fn;
    const std::string qualified = "module.prefill_bs" + std::to_string(bucket);
    iree_status_t s = iree_vm_context_resolve_function(
        session_->context(),
        iree_make_cstring_view(qualified.c_str()),
        &fn);
    if (iree_status_is_ok(s)) {
        s = iree_vm_invoke(session_->context(), fn, IREE_VM_INVOCATION_FLAG_NONE,
                           nullptr, inputs, outputs, iree_allocator_system());
    }
    if (!iree_status_is_ok(s)) {
        const iree_string_view_t msg = iree_status_message(s);
        const std::string detail(
            msg.data == nullptr ? "<unknown>" : msg.data,
            msg.data == nullptr ? 0 : msg.size);
        iree_status_free(s);
        result.error = "eval: prefill_bs" + std::to_string(bucket) +
                       " failed: " + detail;
    } else {
        // Diagnostics: an empty output list after a successful invoke means
        // the result was dropped somewhere; surface the list size.
        log_info("eval: prefill_bs" + std::to_string(bucket) + " invoked, outputs=" +
                 std::to_string((size_t)iree_vm_list_size(outputs)));
    }

    for (int32_t r = 0; r < n_rows; ++r) {
        iree_hal_buffer_view_t* view =
            iree_vm_list_get_buffer_view_retain(outputs, 0);
        if (view == nullptr) {
            result.error = "eval: prefill returned no logits";
            break;
        }
        (void)r;
        std::vector<float> row;
        if (read_row(view, r, &row)) {
            Logits l;
            l.n_vocab = static_cast<int32_t>(row.size());
            l.data = new float[row.size()];
            std::memcpy(l.data, row.data(), row.size() * sizeof(float));
            result.logits.push_back(l);
        }
        iree_hal_buffer_view_release(view);
    }

    iree_vm_list_release(outputs);
    iree_vm_list_release(inputs);
    if (slot_view) iree_hal_buffer_view_release(slot_view);
    if (slot_buf) iree_hal_buffer_release(slot_buf);
    if (pos_view) iree_hal_buffer_view_release(pos_view);
    if (pos_buf) iree_hal_buffer_release(pos_buf);
    if (tok_view) iree_hal_buffer_view_release(tok_view);
    if (tok_buf) iree_hal_buffer_release(tok_buf);
    return result;
}

StepResult Eval::decode(const int32_t* tokens, const int32_t* positions,
                        const int32_t* slots, int32_t n_rows) {
    StepResult result;
    if (session_ == nullptr || !session_->ready()) {
        result.error = "eval: no session";
        return result;
    }
    const int32_t bucket = pick_batch_size(session_->config().decode_bs(), n_rows);
    if (bucket < n_rows) {
        result.error = "eval: no decode_bs bucket covers " + std::to_string(n_rows);
        return result;
    }

    std::string err;
    const std::string fname = "decode_bs" + std::to_string(bucket);
    if (!session_->lookup_function(fname, &err)) {
        result.error = err;
        return result;
    }

    const bool cache_sig = uses_cache_signature();

    std::vector<int32_t> padded_tokens(static_cast<size_t>(bucket), 0);
    std::memcpy(padded_tokens.data(), tokens,
                static_cast<size_t>(n_rows) * sizeof(int32_t));
    std::vector<int32_t> padded_positions =
        std::vector<int32_t>(positions, positions + n_rows);
    padded_positions.resize(bucket, 0);
    std::vector<int32_t> padded_slots(static_cast<size_t>(bucket), 0);
    std::memcpy(padded_slots.data(), slots,
                static_cast<size_t>(n_rows) * sizeof(int32_t));

    std::vector<int64_t> padded_ids64(static_cast<size_t>(bucket), 0);
    std::vector<int64_t> padded_pos64(static_cast<size_t>(bucket), 0);

    iree_hal_allocator_t* allocator = iree_hal_device_allocator(session_->device());
    iree_hal_buffer_t* tok_buf = nullptr;
    iree_hal_buffer_view_t* tok_view = nullptr;
    iree_hal_buffer_t* pos_buf = nullptr;
    iree_hal_buffer_view_t* pos_view = nullptr;
    iree_hal_buffer_t* slot_buf = nullptr;
    iree_hal_buffer_view_t* slot_view = nullptr;

    auto fail_dec = [&]() {
        if (tok_view) iree_hal_buffer_view_release(tok_view);
        if (tok_buf) iree_hal_buffer_release(tok_buf);
        if (pos_view) iree_hal_buffer_view_release(pos_view);
        if (pos_buf) iree_hal_buffer_release(pos_buf);
        if (slot_view) iree_hal_buffer_view_release(slot_view);
        if (slot_buf) iree_hal_buffer_release(slot_buf);
        result.error = "eval: cannot allocate the decode input buffers";
        return result;
    };

    if (cache_sig) {
        for (int32_t r = 0; r < n_rows; ++r) {
            padded_ids64[static_cast<size_t>(r)] = tokens[r];
            padded_pos64[static_cast<size_t>(r)] = positions[r];
        }
        // decode_bsN expects ids [bs, 1] and position_ids [bs, 1].
        if (!make_i64_view(allocator, padded_ids64.data(), bucket, 1, &tok_buf,
                           &tok_view) ||
            !make_i64_view(allocator, padded_pos64.data(), bucket, 1, &pos_buf,
                           &pos_view)) {
            return fail_dec();
        }
    } else {
        if (!make_i32_view(allocator, padded_tokens.data(), bucket, 1, &tok_buf,
                           &tok_view)) {
            result.error = "eval: cannot allocate the decode input buffer";
            return result;
        }
        if (!make_i32_view(allocator, padded_positions.data(), bucket, 1, &pos_buf,
                           &pos_view)) {
            iree_hal_buffer_view_release(tok_view);
            iree_hal_buffer_release(tok_buf);
            result.error = "eval: cannot allocate the decode position buffer";
            return result;
        }
        if (!make_i32_view(allocator, padded_slots.data(), bucket, 1, &slot_buf,
                           &slot_view)) {
            iree_hal_buffer_view_release(tok_view);
            iree_hal_buffer_release(tok_buf);
            iree_hal_buffer_view_release(pos_view);
            iree_hal_buffer_release(pos_buf);
            result.error = "eval: cannot allocate the decode slot buffer";
            return result;
        }
    }

    iree_vm_list_t* inputs = nullptr;
    iree_vm_list_t* outputs = nullptr;
    const iree_vm_type_def_t any = iree_vm_make_undefined_type_def();
    iree_vm_list_create(any, 8, iree_allocator_system(), &inputs);
    iree_vm_list_create(any, 4, iree_allocator_system(), &outputs);
    push_view(inputs, tok_view);
    push_view(inputs, pos_view);
    if (!cache_sig) {
        push_view(inputs, slot_view);
    }

    iree_vm_function_t fn;
    const std::string qualified = "module." + fname;
    iree_status_t s = iree_vm_context_resolve_function(
        session_->context(), iree_make_cstring_view(qualified.c_str()), &fn);
    if (iree_status_is_ok(s)) {
        s = iree_vm_invoke(session_->context(), fn, IREE_VM_INVOCATION_FLAG_NONE,
                           nullptr, inputs, outputs, iree_allocator_system());
    }
    if (!iree_status_is_ok(s)) {
        const iree_string_view_t msg = iree_status_message(s);
        const std::string detail(
            msg.data == nullptr ? "<unknown>" : msg.data,
            msg.data == nullptr ? 0 : msg.size);
        iree_status_free(s);
        result.error = "eval: " + fname + " failed: " + detail;
    }

    for (int32_t r = 0; r < n_rows; ++r) {
        iree_hal_buffer_view_t* view =
            iree_vm_list_get_buffer_view_retain(outputs, 0);
        if (view == nullptr) {
            result.error = "eval: " + fname + " returned no logits";
            break;
        }
        std::vector<float> row;
        if (read_row(view, 0, &row)) {
            Logits l;
            l.n_vocab = static_cast<int32_t>(row.size());
            l.data = new float[row.size()];
            std::memcpy(l.data, row.data(), row.size() * sizeof(float));
            result.logits.push_back(l);
        }
        iree_hal_buffer_view_release(view);
    }

    iree_vm_list_release(outputs);
    iree_vm_list_release(inputs);
    if (slot_view) iree_hal_buffer_view_release(slot_view);
    if (slot_buf) iree_hal_buffer_release(slot_buf);
    if (pos_view) iree_hal_buffer_view_release(pos_view);
    if (pos_buf) iree_hal_buffer_release(pos_buf);
    if (tok_view) iree_hal_buffer_view_release(tok_view);
    if (tok_buf) iree_hal_buffer_release(tok_buf);
    return result;
}

}  // namespace llama_iree