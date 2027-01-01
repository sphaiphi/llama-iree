/* Run prefill_bs1/decode_bs1 through IREE's own tooling layer
 * (iree_tooling_create_instance / create_context_from_flags /
 * iree_tooling_parse_variants / iree_vm_invoke) instead of our hand-rolled
 * session. This is the reference path known to work on the exported model;
 * it isolates "module + runtime are fine" from "our Session setup is wrong".
 *
 * Built in-tree as the `tooling-driver` target (tests/CMakeLists.txt).
 * Not a ctest target; run manually:
 *   ./build/tests/tooling-driver [model.vmfb]
 */
#include <stdio.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/device.h"
#include "iree/io/file_contents.h"
#include "iree/modules/hal/types.h"
#include "iree/modules/io/parameters/module.h"
#include "iree/tooling/device_util.h"
#include "iree/tooling/context_util.h"
#include "iree/tooling/function_io.h"
#include "iree/vm/bytecode/module.h"

/* --- manual buffer construction, copied from runtime/src/eval.cpp -------- */
/* The tooling path (iree_tooling_parse_variants) works; our Session crashed.
 * This isolates whether eval.cpp's hand-rolled alloc/map/view/push sequence
 * is itself the trigger. */
static iree_status_t manual_make_i64_view(
    iree_hal_allocator_t* allocator, const int64_t* src,
    iree_host_size_t rows, iree_host_size_t cols, iree_hal_buffer_t** out_buffer,
    iree_hal_buffer_view_t** out_view) {
  const iree_device_size_t bytes =
      (iree_device_size_t)(rows * cols * sizeof(int64_t));
  iree_hal_buffer_params_t params;
  memset(&params, 0, sizeof(params));
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
#ifdef TD_ADD_MAPPING
  params.usage |= IREE_HAL_BUFFER_USAGE_MAPPING;
#endif
  IREE_RETURN_IF_ERROR(
      iree_hal_allocator_allocate_buffer(allocator, params, bytes, out_buffer));
  iree_hal_buffer_mapping_t mapping;
  memset(&mapping, 0, sizeof(mapping));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
      *out_buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
      0, bytes, &mapping));
  memcpy(mapping.contents.data, src, bytes);
  iree_hal_buffer_unmap_range(&mapping);
  const iree_hal_dim_t shape[2] = {(iree_hal_dim_t)rows, (iree_hal_dim_t)cols};
  IREE_RETURN_IF_ERROR(iree_hal_buffer_view_create(
      *out_buffer, 2, shape, IREE_HAL_ELEMENT_TYPE_SINT_64,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), out_view));
  return iree_ok_status();
}

static iree_status_t manual_push_view(iree_vm_list_t* list,
                                      iree_hal_buffer_view_t* view) {
  iree_vm_ref_t ref = iree_vm_ref_null();
  IREE_RETURN_IF_ERROR(
      iree_vm_ref_wrap_assign(view, iree_hal_buffer_view_type(), &ref));
  return iree_vm_list_push_ref_retain(list, &ref);
}

/* eval-style prefill: ids [1,128] all 1, positions [1,128] = 0..127, built
 * by hand exactly like runtime/src/eval.cpp does. */
static iree_status_t run_manual_prefill(
    iree_vm_context_t* context, iree_hal_device_t* device,
    iree_hal_allocator_t* device_allocator) {
  iree_hal_allocator_t* allocator = iree_hal_device_allocator(device);
  int64_t ids[128], pos[128];
  for (int i = 0; i < 128; ++i) {
    ids[i] = 1;
    pos[i] = i;
  }
  iree_hal_buffer_t* tok_buf = NULL;
  iree_hal_buffer_view_t* tok_view = NULL;
  iree_hal_buffer_t* pos_buf = NULL;
  iree_hal_buffer_view_t* pos_view = NULL;
  IREE_RETURN_IF_ERROR(manual_make_i64_view(
      allocator, ids, 1, 128, &tok_buf, &tok_view));
  IREE_RETURN_IF_ERROR(manual_make_i64_view(
      allocator, pos, 1, 128, &pos_buf, &pos_view));

  iree_vm_list_t* inputs = NULL;
  iree_vm_list_t* outputs = NULL;
  const iree_vm_type_def_t any = iree_vm_make_undefined_type_def();
  IREE_RETURN_IF_ERROR(
      iree_vm_list_create(any, 8, iree_allocator_system(), &inputs));
  IREE_RETURN_IF_ERROR(
      iree_vm_list_create(any, 4, iree_allocator_system(), &outputs));
  IREE_RETURN_IF_ERROR(manual_push_view(inputs, tok_view));
  IREE_RETURN_IF_ERROR(manual_push_view(inputs, pos_view));

  iree_vm_function_t fn;
  IREE_RETURN_IF_ERROR(iree_vm_context_resolve_function(
      context, iree_make_cstring_view("module.prefill_bs1"), &fn));
  printf("invoking module.prefill_bs1 (manual buffers, inputs=%zu)...\n",
         (size_t)iree_vm_list_size(inputs));
  fflush(stdout);
  iree_status_t s = iree_vm_invoke(context, fn, IREE_VM_INVOCATION_FLAG_NONE,
                                   NULL, inputs, outputs,
                                   iree_allocator_system());
  printf("invoke status: %s (outputs=%zu)\n",
         iree_status_is_ok(s) ? "ok" : "FAILED",
         (size_t)iree_vm_list_size(outputs));
  fflush(stdout);
  iree_vm_list_release(outputs);
  iree_vm_list_release(inputs);
  iree_hal_buffer_view_release(tok_view);
  iree_hal_buffer_release(tok_buf);
  iree_hal_buffer_view_release(pos_view);
  iree_hal_buffer_release(pos_buf);
  return s;
}

static iree_status_t run_one(iree_vm_context_t* context,
                             iree_string_view_t function_name,
                             const char** inputs, iree_host_size_t n_inputs,
                             iree_hal_device_t* device,
                             iree_hal_allocator_t* device_allocator) {
  iree_vm_function_t function;
  iree_status_t rs = iree_vm_context_resolve_function(
      context, function_name, &function);
  if (!iree_status_is_ok(rs)) {
    fprintf(stderr, "resolve %.*s FAILED: %s\n", (int)function_name.size,
            function_name.data,
            iree_status_message(rs).data ? iree_status_message(rs).data : "?");
    return rs;
  }

  iree_vm_function_signature_t signature =
      iree_vm_function_signature(&function);
  iree_string_view_t args_cconv, results_cconv;
  IREE_RETURN_IF_ERROR(iree_vm_function_call_get_cconv_fragments(
      &signature, &args_cconv, &results_cconv));

  // Same shape as iree-run-module: parse the textual specs into buffer views
  // on the device, then invoke.
  iree_string_view_t spec_values[8];
  for (iree_host_size_t i = 0; i < n_inputs && i < 8; ++i) {
    spec_values[i] = iree_make_cstring_view(inputs[i]);
  }
  iree_string_view_list_t specs = {
      .count = n_inputs < 8 ? n_inputs : 8,
      .values = spec_values,
  };

  iree_vm_list_t* inputs_list = NULL;
  iree_status_t ps = iree_tooling_parse_variants(
      args_cconv, specs, device, device_allocator, iree_allocator_system(),
      &inputs_list);
  if (!iree_status_is_ok(ps)) {
    fprintf(stderr, "parse_variants FAILED: %s\n",
            iree_status_message(ps).data ? iree_status_message(ps).data : "?");
    return ps;
  }

  iree_vm_list_t* outputs = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_create(
      iree_vm_make_undefined_type_def(), 16, iree_allocator_system(),
      &outputs));

  printf("invoking %.*s with %zu inputs...\n", (int)function_name.size,
         function_name.data, (size_t)n_inputs);
  fflush(stdout);
  iree_status_t status = iree_vm_invoke(
      context, function, IREE_VM_INVOCATION_FLAG_NONE, /*policy=*/NULL,
      inputs_list, outputs, iree_allocator_system());
  printf("invoke status: %s (outputs=%zu)\n",
         iree_status_is_ok(status) ? "ok" : "FAILED",
         (size_t)iree_vm_list_size(outputs));
  fflush(stdout);
  iree_vm_list_release(inputs_list);
  iree_vm_list_release(outputs);
  return status;
}

/* Declared in spike/eval_driver.c (linked into the same binary for the
 * static-vs-shared linkage bisection). */
int eval_driver_main(int argc, char** argv);

int main(int argc, char** argv) {
  setvbuf(stderr, NULL, _IONBF, 0);
  fprintf(stderr, "TD: start argc=%d\n", argc);
  /* --eval [dir]: run the eval_driver flow (static libllama-iree linkage
   * bisection) instead of building any context here. Flag may be anywhere. */
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--eval") == 0) {
      if (i + 1 >= argc) {
        fprintf(stderr, "usage: tooling-driver --eval [model-dir]\n");
        return 2;
      }
      /* eval_driver_main expects argv[1] = model dir. */
      char* shift[2] = {(char*)argv[0], argv[i + 1]};
      return eval_driver_main(2, shift);
    }
  }

  const char* module_path =
      argc > 1 ? argv[1] : "models/functiongemma-270m-it/model.vmfb";

  iree_vm_instance_t* instance = NULL;
  if (!iree_status_is_ok(
          iree_tooling_create_instance(iree_allocator_system(), &instance))) {
    fprintf(stderr, "instance create failed\n");
    return 1;
  }

  // Map the vmfb exactly like iree-tooling does (mmap + bytecode module).
  iree_io_file_contents_t* contents = NULL;
  if (!iree_status_is_ok(iree_io_file_contents_map(
          iree_make_cstring_view(module_path), IREE_IO_FILE_ACCESS_READ,
          iree_allocator_system(), &contents))) {
    fprintf(stderr, "module map failed\n");
    return 1;
  }
  iree_vm_module_t* module = NULL;
  if (!iree_status_is_ok(iree_vm_bytecode_module_create(
          instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE, contents->const_buffer,
          iree_io_file_contents_deallocator(contents), iree_allocator_system(),
          &module))) {
    fprintf(stderr, "module load failed\n");
    return 1;
  }

  /* Environment-parameterized context shapes (bisect the Session delta):
   *   TD_TWO_MODULES=1  create an (empty) io.parameters module and pass
   *                     {params, main} instead of {main}
   *   TD_NO_MAIN_CTX=1  build the context WITHOUT the vmfb module first,
   *                     then push the vmfb module afterwards -- the inverse
   *                     of Session's order. */
  const char* env_two = getenv("TD_TWO_MODULES");
  const char* env_nomain = getenv("TD_NO_MAIN_CTX");
  const int two = env_two != NULL && env_two[0] == '1';
  iree_vm_module_t* params_mod = NULL;
  if (two) {
    iree_status_t ps = iree_io_parameters_module_create(
        instance, 0, NULL, iree_allocator_system(), &params_mod);
    if (!iree_status_is_ok(ps)) {
      fprintf(stderr, "params module create failed\n");
      return 1;
    }
  }

  iree_vm_context_t* context = NULL;
  iree_hal_device_list_t* device_list = NULL;
  iree_hal_allocator_t* device_allocator = NULL;
  if (env_nomain != NULL && env_nomain[0] == '1') {
    /* NOTE: TD_NO_MAIN_CTX alone passes {NULL} and crashes in
     * iree_vm_module_enumerate_dependencies -- a tooling bug, not the bug
     * under study. Use TD_NO_MAIN_CTX=1 TD_TWO_MODULES=1 for the real repro. */
    iree_vm_module_t* mods[1] = {params_mod};
    if (!two) {
      fprintf(stderr, "TD_NO_MAIN_CTX requires TD_TWO_MODULES=1\n");
      return 2;
    }
    if (!iree_status_is_ok(iree_tooling_create_context_from_flags(
            instance, 1, mods, iree_make_cstring_view("local-task"),
            iree_allocator_system(), &context, &device_list, &device_allocator,
            NULL))) {
      fprintf(stderr, "context create failed\n");
      return 1;
    }
    fprintf(stderr, "TD: context created, registering module...\n");
    fflush(stderr);
    iree_status_t rs = iree_vm_context_register_modules(context, 1, &module);
    fprintf(stderr, "TD: register returned %s: %s\n",
            iree_status_is_ok(rs) ? "ok" : "FAILED",
            rs && iree_status_message(rs).data
                ? iree_status_message(rs).data
                : "-");
    fflush(stderr);
    if (!iree_status_is_ok(rs)) {
      fprintf(stderr, "push module failed\n");
      return 1;
    }
  } else if (getenv("TD_CREATE_EMPTY") != NULL &&
             getenv("TD_CREATE_EMPTY")[0] == '1') {
    /* Zero-module context, then register the vmfb afterwards. */
    iree_status_t cs = iree_vm_context_create_with_modules(
        instance, IREE_VM_CONTEXT_FLAG_NONE, 0, NULL,
        iree_allocator_system(), &context);
    if (!iree_status_is_ok(cs)) {
      fprintf(stderr, "empty context create failed: %s\n",
              iree_status_message(cs).data);
      iree_status_free(cs);
      return 1;
    }
    iree_status_t ps = iree_vm_context_register_modules(context, 1, &module);
    if (!iree_status_is_ok(ps)) {
      fprintf(stderr, "register module failed: %s\n",
              iree_status_message(ps).data);
      iree_status_free(ps);
      return 1;
    }
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    iree_status_t ds = iree_hal_create_devices_from_flags(
        iree_hal_available_driver_registry(),
        iree_make_cstring_view("local-task"), &create_params,
        iree_allocator_system(), &device_list);
    if (!iree_status_is_ok(ds)) {
      fprintf(stderr, "device create failed: %s\n",
              iree_status_message(ds).data);
      iree_status_free(ds);
      return 1;
    }
  } else if (two) {
    iree_vm_module_t* mods[2] = {params_mod, module};
    if (!iree_status_is_ok(iree_tooling_create_context_from_flags(
            instance, 2, mods, iree_make_cstring_view("local-task"),
            iree_allocator_system(), &context, &device_list, &device_allocator,
            NULL))) {
      fprintf(stderr, "context create failed\n");
      return 1;
    }
  } else {
    if (!iree_status_is_ok(iree_tooling_create_context_from_flags(
            instance, 1, &module, iree_make_cstring_view("local-task"),
            iree_allocator_system(), &context, &device_list, &device_allocator,
            NULL))) {
      fprintf(stderr, "context create failed\n");
      return 1;
    }
  }
  iree_hal_device_t* device =
      device_list ? iree_hal_device_list_at(device_list, 0) : NULL;

  /* --manual: eval.cpp-style hand-rolled buffers instead of parse_variants. */
  if (argc > 2 && strcmp(argv[2], "--manual") == 0) {
    iree_status_t sm = run_manual_prefill(context, device, device_allocator);
    printf("manual=%s\n", iree_status_is_ok(sm) ? "ok" : "FAILED");
    return iree_status_is_ok(sm) ? 0 : 1;
  }

  /* TEMP: prefill-first ordering to test whether the crash depends on
   * decode having run first (Session/Eval only ever calls prefill). */
  if (getenv("TD_PREFILL_FIRST") != NULL) {
    char pre_ids[64], pre_pos[1024];
    snprintf(pre_ids, sizeof(pre_ids), "1x128xi64=1");
    size_t off = (size_t)snprintf(pre_pos, sizeof(pre_pos), "1x128xi64=");
    for (int i = 0; i < 128; ++i) {
      off += (size_t)snprintf(pre_pos + off, sizeof(pre_pos) - off, "%s%d",
                              i ? "," : "", i);
    }
    const char* pre_inputs[2] = {pre_ids, pre_pos};
    iree_status_t s2 = run_one(context,
                               iree_make_cstring_view("module.prefill_bs1"),
                               pre_inputs, 2, device, device_allocator);
    printf("prefill=%s\n", iree_status_is_ok(s2) ? "ok" : "FAILED");
    return iree_status_is_ok(s2) ? 0 : 1;
  }

  // decode first (small), then prefill (the case our Session crashes on).
  const char* dec_inputs[] = {"1x1xi64=7", "1x1xi64=128"};
  iree_status_t s1 = run_one(context, iree_make_cstring_view("module.decode_bs1"),
                             dec_inputs, 2, device, device_allocator);

  char pre_ids[64], pre_pos[1024];
  snprintf(pre_ids, sizeof(pre_ids), "1x128xi64=1");
  size_t off =
      (size_t)snprintf(pre_pos, sizeof(pre_pos), "1x128xi64=");
  for (int i = 0; i < 128; ++i) {
    off += (size_t)snprintf(pre_pos + off, sizeof(pre_pos) - off, "%s%d",
                            i ? "," : "", i);
  }
  const char* pre_inputs[2] = {pre_ids, pre_pos};
  iree_status_t s2 = run_one(context, iree_make_cstring_view("module.prefill_bs1"),
                             pre_inputs, 2, device, device_allocator);

  printf("decode=%s prefill=%s\n",
         iree_status_is_ok(s1) ? "ok" : "FAILED",
         iree_status_is_ok(s2) ? "ok" : "FAILED");
  return iree_status_is_ok(s1) && iree_status_is_ok(s2) ? 0 : 1;
}