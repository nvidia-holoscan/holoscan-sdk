// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime_gpu_resident_graph.hpp"

#include <cuda_runtime.h>
#include <nvml.h>
#include <cuda/atomic>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../cuda_execution/cuda_driver_entry_points.hpp"
#include "runtime_cuda_condition.hpp"
#include "runtime_cuda_execution_resources.hpp"
#include "runtime_gpu_resident_body.hpp"
#include "runtime_gpu_resident_control.hpp"
#include "runtime_gpu_resident_notification.hpp"
#include "scoped_cuda_device.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace holoscan::detail {
namespace {
// Load NVML only for the startup driver-release query; it is an optional runtime dependency.
class NVMLLibrary {
 public:
  NVMLLibrary(const NVMLLibrary&) = delete;
  NVMLLibrary& operator=(const NVMLLibrary&) = delete;
#if defined(_WIN32)
  NVMLLibrary() : handle_(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
    if (handle_) {
      return;
    }
    // Standard Windows driver installs use NVSMI; DCH installs use System32. Neither needs
    // PATH or the current directory to participate in DLL resolution.
    const auto size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0U);
    if (size == 0U) {
      return;
    }
    std::wstring path(size, L'\0');
    const auto length = GetEnvironmentVariableW(L"ProgramW6432", path.data(), size);
    if (length == 0U || length >= size) {
      return;
    }
    path.resize(length);
    path.append(L"\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    handle_ = LoadLibraryExW(
        path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  }
  ~NVMLLibrary() {
    if (handle_) {
      FreeLibrary(handle_);
    }
  }
  void* symbol(const char* name) const {
    return handle_ ? reinterpret_cast<void*>(GetProcAddress(handle_, name)) : nullptr;
  }

 private:
  HMODULE handle_{};
#else
  NVMLLibrary() : handle_(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL)) {}
  ~NVMLLibrary() {
    if (handle_) {
      dlclose(handle_);
    }
  }
  void* symbol(const char* name) const { return handle_ ? dlsym(handle_, name) : nullptr; }

 private:
  void* handle_{};
#endif
};

std::string query_driver_release() {
  NVMLLibrary library;
  const auto initialize = reinterpret_cast<decltype(&nvmlInit_v2)>(library.symbol("nvmlInit_v2"));
  const auto initialize_with_flags =
      reinterpret_cast<decltype(&nvmlInitWithFlags)>(library.symbol("nvmlInitWithFlags"));
  const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(library.symbol("nvmlShutdown"));
  const auto query = reinterpret_cast<decltype(&nvmlSystemGetDriverVersion)>(
      library.symbol("nvmlSystemGetDriverVersion"));
  if (!shutdown || !query) {
    return {};
  }
  // Driver-release queries do not require device attachment. Some configurations, including
  // NVML_MPS_DEVICE_ENUMERATION=1, reject NO_ATTACH; retain ordinary initialization as fallback.
  const bool no_attach =
      initialize_with_flags && initialize_with_flags(NVML_INIT_FLAG_NO_ATTACH) == NVML_SUCCESS;
  if (!no_attach && (!initialize || initialize() != NVML_SUCCESS)) {
    return {};
  }
  struct Session {
    decltype(&nvmlShutdown) shutdown;
    ~Session() { static_cast<void>(shutdown()); }
  } session{shutdown};
  std::array<char, NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE> release{};
  if (query(release.data(), static_cast<unsigned>(release.size())) != NVML_SUCCESS) {
    return {};
  }
  const auto end = std::find(release.begin(), release.end(), '\0');
  return end != release.end() ? std::string(release.begin(), end) : std::string{};
}

std::mutex& device_claim_mutex() {
  static std::mutex value;
  return value;
}
std::set<int>& device_claims() {
  static std::set<int> value;
  return value;
}

__device__ bool stopping(GPUControl* state) {
  return cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>{state->stop}.load(
             cuda::memory_order_acquire) != 0U;
}

__global__ void accept_condition(CUDAConditionResult* result, GPUControl* control,
                                 cudaGraphConditionalHandle body) {
  if (result->error != 0U) {
    control->error = result->error;
  }
  if (result->ready > 1U) {
    control->protocol_error = 1U;
  }
  const bool accepted = !stopping(control) && control->error == 0U &&
                        control->protocol_error == 0U && result->ready == 1U;
  cudaGraphSetConditional(body, accepted ? 1U : 0U);
}

__global__ void retire_activation(GPUControl* control) {
  ++control->completed;
}

__global__ void continue_running(GPUControl* control, std::uint64_t limit, bool finite,
                                 cudaGraphConditionalHandle run) {
  const bool active = !stopping(control) && control->error == 0U && control->protocol_error == 0U &&
                      (!finite || control->completed < limit);
  cudaGraphSetConditional(run, active ? 1U : 0U);
}

expected<void, Error> checked(cudaError_t status, const char* api, bool setup = false) {
  if (status == cudaSuccess) {
    return {};
  }
  // Unsupported setup can select validated host replay. After setup, every native failure
  // fails execution; it cannot reopen backend selection or be reported as a missing capability.
  Error error{setup && status == cudaErrorNotSupported ? ErrorCode::kNotSupported
                                                       : ErrorCode::kFailure};
  try {
    error.message.assign("GPU-resident graph: ")
        .append(api)
        .append(": ")
        .append(cudaGetErrorName(status));
  } catch (...) {
    error.message.clear();
  }
  return make_unexpected(std::move(error));
}

bool device_pointer(const void* pointer) {
  cudaPointerAttributes attributes{};
  return pointer != nullptr && cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess &&
         attributes.type == cudaMemoryTypeDevice;
}

// Node inspection cannot identify device-side cudaGraphLaunch() inside a kernel. CUDA forbids
// it and dynamic parallelism in conditional bodies. cudaGraphInstantiate() rejects some such
// kernels, but some drivers admit device graph launch and later fail to complete. Kernel
// developers must avoid both: their use here is undefined behavior. The framework does not
// inspect kernel instructions or promise to detect this misuse. Existing failed completion
// proofs retain owners/device claims for quarantine.
// https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-node-body-graph-requirements
expected<void, Error> validate_body(cudaGraph_t graph, bool& has_device_copies) {
  std::size_t count{};
  if (auto valid = checked(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes");
      !valid) {
    return valid;
  }
  std::vector<cudaGraphNode_t> nodes(count);
  if (auto valid = checked(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes");
      !valid) {
    return valid;
  }
  for (const auto node : nodes) {
    cudaGraphNodeType type{};
    if (auto valid = checked(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType"); !valid) {
      return valid;
    }
    switch (type) {
      case cudaGraphNodeTypeKernel:
      case cudaGraphNodeTypeEmpty:
        break;
      case cudaGraphNodeTypeGraph: {
        cudaGraph_t child{};
        if (auto valid = checked(cudaGraphChildGraphNodeGetGraph(node, &child),
                                 "cudaGraphChildGraphNodeGetGraph");
            !valid) {
          return valid;
        }
        if (auto valid = validate_body(child, has_device_copies); !valid) {
          return valid;
        }
        break;
      }
      case cudaGraphNodeTypeMemcpy: {
        cudaMemcpy3DParms parameters{};
        if (auto valid = checked(cudaGraphMemcpyNodeGetParams(node, &parameters),
                                 "cudaGraphMemcpyNodeGetParams");
            !valid) {
          return valid;
        }
        if (parameters.srcArray != nullptr || parameters.dstArray != nullptr ||
            !device_pointer(parameters.srcPtr.ptr) || !device_pointer(parameters.dstPtr.ptr)) {
          return make_unexpected(Error{ErrorCode::kNotSupported, "conditional body CPU transfer"});
        }
        has_device_copies = true;
        break;
      }
      case cudaGraphNodeTypeMemset: {
        cudaMemsetParams parameters{};
        if (auto valid = checked(cudaGraphMemsetNodeGetParams(node, &parameters),
                                 "cudaGraphMemsetNodeGetParams");
            !valid) {
          return valid;
        }
        if (!device_pointer(parameters.dst)) {
          return make_unexpected(Error{ErrorCode::kNotSupported, "conditional body host memset"});
        }
        break;
      }
      default:
        return make_unexpected(Error{ErrorCode::kNotSupported,
                                     "conditional body requires kernels, device copies/memsets, "
                                     "empty nodes or compatible child graphs"});
    }
  }
  return {};
}

cudaError_t add_kernel(cudaGraphNode_t* node, cudaGraph_t graph, cudaGraphNode_t dependency,
                       void* function, void** arguments) {
  cudaKernelNodeParams parameters{};
  parameters.func = function;
  parameters.gridDim = dim3{1};
  parameters.blockDim = dim3{1};
  parameters.kernelParams = arguments;
  return cudaGraphAddKernelNode(
      node, graph, dependency ? &dependency : nullptr, dependency ? 1U : 0U, &parameters);
}
// Conditional child graphs containing memcpy nodes can fail to instantiate on R615 and newer.
// Replace copies only in the controller's clone, preserving the captured graph for host replay.
constexpr unsigned kCopyBlockThreads = 256U;
constexpr std::size_t kCopyMaxBlocks = 4096U;

// Copy fixed-width words with a grid-stride loop. The host chooses a word width that divides both
// addresses and the byte count, because a misaligned multi-byte access is invalid on the device.
template <typename Word>
__global__ void copy_device_words(Word* destination, const Word* source, std::size_t count) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count;
       index += stride) {
    destination[index] = source[index];
  }
}

Error with_driver_info(Error error, GPUResidentDriverInfo info) {
  error.message.append("; NVIDIA driver release: ")
      .append(info.release.empty() ? "not queried or unavailable" : info.release)
      .append("; CUDA driver API version: ")
      .append(std::to_string(info.cuda_api_version));
  return error;
}

Error copy_defect_fallback(const char* reason, GPUResidentDriverInfo info,
                           const std::string& detail = {}) {
  Error error{ErrorCode::kNotSupported};
  error.message.assign("conditional body memcpy ")
      .append(reason)
      .append("; this CUDA driver cannot instantiate copy nodes in conditional child graphs");
  if (!detail.empty()) {
    error.message.append(": ").append(detail);
  }
  return with_driver_info(std::move(error), info);
}

expected<std::vector<cudaGraphNode_t>, Error> graph_nodes(cudaGraph_t graph) {
  std::size_t count{};
  if (auto valid = checked(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes");
      !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  std::vector<cudaGraphNode_t> nodes(count);
  if (auto valid = checked(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes");
      !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  return nodes;
}

// A copy kernel can stand in for a copy node only when the node moves one contiguous byte range
// between allocations of the controller's device.
bool replaceable_copy(const cudaMemcpy3DParms& parameters, int device) {
  cudaPointerAttributes source{}, destination{};
  return parameters.srcArray == nullptr && parameters.dstArray == nullptr &&
         parameters.extent.height <= 1U && parameters.extent.depth <= 1U &&
         parameters.srcPos.y == 0U && parameters.srcPos.z == 0U && parameters.dstPos.y == 0U &&
         parameters.dstPos.z == 0U &&
         cudaPointerGetAttributes(&source, parameters.srcPtr.ptr) == cudaSuccess &&
         cudaPointerGetAttributes(&destination, parameters.dstPtr.ptr) == cudaSuccess &&
         source.type == cudaMemoryTypeDevice && destination.type == cudaMemoryTypeDevice &&
         source.device == device && destination.device == device;
}

// Reject, before any device claim, a body whose copies the controller could not replace.
expected<void, Error> require_replaceable_copies(cudaGraph_t graph, int device,
                                                 GPUResidentDriverInfo driver_info) {
  auto nodes = graph_nodes(graph);
  if (!nodes) {
    return make_unexpected(std::move(nodes.error()));
  }
  for (const auto node : *nodes) {
    cudaGraphNodeType type{};
    if (auto valid = checked(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType"); !valid) {
      return valid;
    }
    if (type == cudaGraphNodeTypeGraph) {
      cudaGraph_t child{};
      if (auto valid = checked(cudaGraphChildGraphNodeGetGraph(node, &child),
                               "cudaGraphChildGraphNodeGetGraph");
          !valid) {
        return valid;
      }
      if (auto valid = require_replaceable_copies(child, device, driver_info); !valid) {
        return valid;
      }
    } else if (type == cudaGraphNodeTypeMemcpy) {
      cudaMemcpy3DParms parameters{};
      if (auto valid = checked(cudaGraphMemcpyNodeGetParams(node, &parameters),
                               "cudaGraphMemcpyNodeGetParams");
          !valid) {
        return valid;
      }
      if (!replaceable_copy(parameters, device)) {
        return make_unexpected(copy_defect_fallback(
            "is not one contiguous range on the controller device", driver_info));
      }
    }
  }
  return {};
}

// Validation has already established node compatibility and recursively found device copies.
expected<void, Error> validate_copy_policy(cudaGraph_t graph, GPUResidentCopyPolicy policy,
                                           int device, bool has_device_copies,
                                           GPUResidentDriverInfo driver_info) {
  if (!has_device_copies) {
    return {};
  }
  // A production controller has an admitted CUDA API version. Keep this branch as defense in
  // depth for direct validation or future callers without usable version information.
  if (policy == GPUResidentCopyPolicy::kHostReplay) {
    return make_unexpected(
        with_driver_info(Error{ErrorCode::kNotSupported,
                               "conditional body memcpy selects host replay because "
                               "the NVIDIA driver capabilities are unknown"},
                         driver_info));
  }
  return policy == GPUResidentCopyPolicy::kRewrite
             ? require_replaceable_copies(graph, device, driver_info)
             : expected<void, Error>{};
}

using NeighborQuery = cudaError_t(CUDARTAPI*)(cudaGraphNode_t, cudaGraphNode_t*, cudaGraphEdgeData*,
                                              std::size_t*);

// Return default-edge dependencies or dependents. CUDA returns cudaErrorLossyQuery if omitting
// edge data would lose a non-default dependency; reject it and select host replay before editing.
expected<std::vector<cudaGraphNode_t>, Error> neighbors(cudaGraphNode_t node, NeighborQuery query,
                                                        const char* api) {
  std::size_t count{};
  if (auto valid = checked(query(node, nullptr, nullptr, &count), api); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  std::vector<cudaGraphNode_t> nodes(count);
  if (count != 0U) {
    if (auto valid = checked(query(node, nodes.data(), nullptr, &count), api); !valid) {
      return make_unexpected(std::move(valid.error()));
    }
  }
  return nodes;
}

// Kernel, arguments and grid that copy the byte range of one replaceable copy node.
struct CopyLaunch {
  void* function{};
  void* destination{};
  const void* source{};
  std::size_t count{};
  unsigned blocks{};
};

CopyLaunch copy_launch(const cudaMemcpy3DParms& parameters) {
  // Without a CUDA array, memcpy positions and extents count bytes.
  CopyLaunch launch;
  launch.destination = static_cast<unsigned char*>(parameters.dstPtr.ptr) + parameters.dstPos.x;
  launch.source = static_cast<const unsigned char*>(parameters.srcPtr.ptr) + parameters.srcPos.x;
  const std::size_t bytes = parameters.extent.width;
  const auto alignment = reinterpret_cast<std::uintptr_t>(launch.destination) |
                         reinterpret_cast<std::uintptr_t>(launch.source) | bytes;
  std::size_t width{1U};
  launch.function = reinterpret_cast<void*>(&copy_device_words<unsigned char>);
  if (alignment % 8U == 0U) {
    width = 8U;
    launch.function = reinterpret_cast<void*>(&copy_device_words<std::uint64_t>);
  } else if (alignment % 4U == 0U) {
    width = 4U;
    launch.function = reinterpret_cast<void*>(&copy_device_words<std::uint32_t>);
  }
  launch.count = bytes / width;
  launch.blocks = static_cast<unsigned>(std::clamp(
      (launch.count + kCopyBlockThreads - 1U) / kCopyBlockThreads, std::size_t{1}, kCopyMaxBlocks));
  return launch;
}

// Replace one copy node with a kernel node that has the same dependencies and dependents, so
// the order of the surrounding work does not change.
expected<void, Error> replace_copy_node(cudaGraph_t graph, cudaGraphNode_t node,
                                        RuntimeCudaExecutionTestControl* test_control) {
  cudaMemcpy3DParms parameters{};
  if (auto valid =
          checked(cudaGraphMemcpyNodeGetParams(node, &parameters), "cudaGraphMemcpyNodeGetParams");
      !valid) {
    return valid;
  }
  auto dependencies =
      neighbors(node, &cudaGraphNodeGetDependencies, "cudaGraphNodeGetDependencies");
  if (!dependencies) {
    return make_unexpected(std::move(dependencies.error()));
  }
  auto dependents =
      neighbors(node, &cudaGraphNodeGetDependentNodes, "cudaGraphNodeGetDependentNodes");
  if (!dependents) {
    return make_unexpected(std::move(dependents.error()));
  }
  auto launch = copy_launch(parameters);
  // Load the kernel now. A missing image is reported here instead of during instantiation, and
  // no module load is left for the time the persistent graph is running.
  cudaFuncAttributes attributes{};
  if (auto valid =
          checked(cudaFuncGetAttributes(&attributes, launch.function), "cudaFuncGetAttributes");
      !valid) {
    return valid;
  }
  void* arguments[]{&launch.destination, &launch.source, &launch.count};
  cudaKernelNodeParams kernel{};
  kernel.func = launch.function;
  kernel.gridDim = dim3{launch.blocks};
  kernel.blockDim = dim3{kCopyBlockThreads};
  kernel.kernelParams = arguments;
  cudaGraphNode_t replacement{};
  if (auto valid = checked(
          test_control && test_control->should_fail(
                              RuntimeCudaExecutionFailurePoint::kGPUResidentCopyReplacement)
              ? cudaErrorUnknown
              : cudaGraphAddKernelNode(
                    &replacement, graph, dependencies->data(), dependencies->size(), &kernel),
          "cudaGraphAddKernelNode");
      !valid) {
    return valid;
  }
  for (const auto dependent : *dependents) {
    if (auto valid = checked(cudaGraphAddDependencies(graph, &replacement, &dependent, nullptr, 1U),
                             "cudaGraphAddDependencies");
        !valid) {
      return valid;
    }
  }
  return checked(cudaGraphDestroyNode(node), "cudaGraphDestroyNode");
}

// Replace every copy node in the graph that a child-graph node owns, and in its child graphs.
// Return the number of replaced nodes.
expected<std::size_t, Error> replace_device_copies(cudaGraphNode_t owner,
                                                   RuntimeCudaExecutionTestControl* test_control) {
  cudaGraph_t graph{};
  if (auto valid = checked(cudaGraphChildGraphNodeGetGraph(owner, &graph),
                           "cudaGraphChildGraphNodeGetGraph");
      !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  auto nodes = graph_nodes(graph);
  if (!nodes) {
    return make_unexpected(std::move(nodes.error()));
  }
  std::size_t replaced{};
  for (const auto node : *nodes) {
    cudaGraphNodeType type{};
    if (auto valid = checked(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType"); !valid) {
      return make_unexpected(std::move(valid.error()));
    }
    if (type == cudaGraphNodeTypeGraph) {
      auto nested = replace_device_copies(node, test_control);
      if (!nested) {
        return nested;
      }
      replaced += *nested;
    } else if (type == cudaGraphNodeTypeMemcpy) {
      if (auto valid = replace_copy_node(graph, node, test_control); !valid) {
        return make_unexpected(std::move(valid.error()));
      }
      ++replaced;
    }
  }
  return replaced;
}
}  // namespace

const std::string& gpu_resident_driver_release() {
  static const std::string release = query_driver_release();
  return release;
}

expected<void, Error> validate_gpu_resident_body(cudaGraph_t graph, GPUResidentCopyPolicy policy,
                                                 int device, GPUResidentDriverInfo driver_info) {
  bool has_device_copies{};
  if (auto valid = validate_body(graph, has_device_copies); !valid) {
    return valid;
  }
  return validate_copy_policy(graph, policy, device, has_device_copies, driver_info);
}

struct RuntimeGPUResidentGraph::Impl {
  std::size_t replaced_device_copies{};
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  cudaEvent_t terminal{};
  CUDAConditionResult* result{};
  GPUControl* host{};
  GPUControl* device{};
  std::string name;
  bool submitted{};
  mutable bool done{};
  cudaStream_t stream{};
  bool terminal_recorded{};
  bool lazy_module_loading{};
  mutable bool error_observed{};
  mutable bool context_error_observed{};
  std::optional<int> claimed_device;
  std::shared_ptr<RuntimeCudaExecutionTestControl> test_control;
  std::uint64_t final_completed{};
  std::shared_ptr<RuntimeGPUResidentCompletion> completion{
      std::make_shared<RuntimeGPUResidentCompletion>()};
};

RuntimeGPUResidentGraph::RuntimeGPUResidentGraph() : impl_(std::make_unique<Impl>()) {}
RuntimeGPUResidentGraph::~RuntimeGPUResidentGraph() {
  // The session's checked path quarantines the complete run closure. A standalone or partial
  // construction cleanup must also retain native handles and its device claim on failed proof.
  if (!shutdown()) {
    static_cast<void>(impl_.release());
  }
}

expected<std::unique_ptr<RuntimeGPUResidentGraph>, Error> RuntimeGPUResidentGraph::create(
    cudaGraph_t body, CUDAConditionKernel kernel, std::string name,
    std::optional<std::uint64_t> limit,
    std::shared_ptr<RuntimeCudaExecutionTestControl> test_control) {
  // Native setup errors are returned with their own status. Retire CUDA last-error state after
  // partial-owner destruction so a handled fallback cannot poison the host replay path.
  struct HandledSetupError {
    bool admitted{};
    ~HandledSetupError() {
      if (!admitted) {
        static_cast<void>(cudaGetLastError());
      }
    }
  } setup_error;
  int device{}, driver{}, mapped{};
  if (auto valid = checked(cudaGetDevice(&device), "cudaGetDevice"); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  if (auto valid = checked(cudaDriverGetVersion(&driver), "cudaDriverGetVersion"); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  const auto mapping_status =
      test_control && test_control->should_fail(
                          RuntimeCudaExecutionFailurePoint::kGPUResidentMappedHostProbe)
          ? cudaErrorUnknown
          : cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device);
  if (auto valid = checked(mapping_status, "cudaDeviceGetAttribute"); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  if (driver < 12030 || mapped == 0) {
    return make_unexpected(Error{ErrorCode::kNotSupported,
                                 "GPU-resident execution requires CUDA conditional graphs and "
                                 "mapped host memory"});
  }
  bool has_device_copies{};
  if (auto valid = validate_body(body, has_device_copies); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  GPUResidentDriverInfo driver_info{.cuda_api_version = driver};
  if (gpu_resident_needs_driver_release(has_device_copies, driver) &&
      !(test_control &&
        test_control->should_fail(RuntimeCudaExecutionFailurePoint::kGPUResidentNVMLQuery))) {
    driver_info.release = gpu_resident_driver_release();
  }
  auto copy_policy = select_gpu_resident_copy_policy(driver_info.release, driver);
  if (test_control && (test_control->failure_point() ==
                           RuntimeCudaExecutionFailurePoint::kGPUResidentCopyReplacement ||
                       test_control->should_fail(
                           RuntimeCudaExecutionFailurePoint::kGPUResidentChildGraphCopyDefect))) {
    copy_policy = GPUResidentCopyPolicy::kRewrite;
  }
  if (auto valid = validate_copy_policy(body, copy_policy, device, has_device_copies, driver_info);
      !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  auto owner = std::make_unique<RuntimeGPUResidentGraph>();
  auto& state = *owner->impl_;
  state.test_control = std::move(test_control);
#if HOLOSCAN_CUDA_DRIVER_ENTRY_POINTS_AVAILABLE
  if (state.test_control) {
    using GetContext = CUresult (*)(CUcontext*);
    const auto get = cuda_execution_detail::resolve_driver_entry_point<GetContext>(
        "cuCtxGetCurrent", cuda_execution_detail::kCUDADriverABIVersion12030);
    CUcontext current{};
    if (get && (*get)(&current) == CUDA_SUCCESS) {
      state.test_control->observed_gpu_context.store(current);
    }
  }
#endif
  {
    const std::lock_guard lock{device_claim_mutex()};
    if (!device_claims().insert(device).second) {
      return make_unexpected(Error{ErrorCode::kNotSupported,
                                   "another GPU-resident partition already owns this device"});
    }
    state.claimed_device = device;
  }
  for (const auto function : {reinterpret_cast<const void*>(accept_condition),
                              reinterpret_cast<const void*>(retire_activation),
                              reinterpret_cast<const void*>(continue_running)}) {
    cudaFuncAttributes attributes{};
    const auto status =
        state.test_control &&
                state.test_control->should_fail(
                    RuntimeCudaExecutionFailurePoint::kGPUResidentControllerKernelUnavailable)
            ? cudaErrorNoKernelImageForDevice
            : cudaFuncGetAttributes(&attributes, function);
    if (status != cudaSuccess) {
      return make_unexpected(Error{
          ErrorCode::kFailure,
          std::string{"GPU-resident controller kernel unavailable: "}
              .append(cudaGetErrorName(status))
              .append("; rebuild Holoscan with CUDA architectures or PTX for this GPU; "
                      "a native-only build cannot be moved to a different GPU architecture")});
    }
  }
#if HOLOSCAN_CUDA_DRIVER_ENTRY_POINTS_AVAILABLE
  using GetLoadingMode = CUresult (*)(CUmoduleLoadingMode*);
  const auto get_loading = cuda_execution_detail::resolve_driver_entry_point<GetLoadingMode>(
      "cuModuleGetLoadingMode", cuda_execution_detail::kCUDADriverABIVersion12030);
  CUmoduleLoadingMode mode{};
  state.lazy_module_loading =
      get_loading && (*get_loading)(&mode) == CUDA_SUCCESS && mode == CU_MODULE_LAZY_LOADING;
#endif
  const char* last_api = "CUDA graph setup";
  const auto record = [&](const char* api, cudaError_t value) {
    last_api = api;
    return value;
  };
  state.name = std::move(name);
  cudaError_t status =
      record("cudaHostAlloc",
             cudaHostAlloc(
                 reinterpret_cast<void**>(&state.host), sizeof(GPUControl), cudaHostAllocMapped));
  if (status == cudaSuccess) {
    std::construct_at(state.host);
    status =
        record("cudaHostGetDevicePointer",
               cudaHostGetDevicePointer(reinterpret_cast<void**>(&state.device), state.host, 0U));
  }
  if (status == cudaSuccess) {
    status = record("cudaMalloc",
                    cudaMalloc(reinterpret_cast<void**>(&state.result), sizeof(*state.result)));
  }
  if (status == cudaSuccess) {
    status = record("cudaEventCreateWithFlags",
                    cudaEventCreateWithFlags(&state.terminal, cudaEventDisableTiming));
  }
  if (status == cudaSuccess) {
    status = record("cudaGraphCreate", cudaGraphCreate(&state.graph, 0U));
  }
  cudaGraphConditionalHandle run{}, fire{};
  if (status == cudaSuccess) {
    status = record("cudaGraphConditionalHandleCreate",
                    cudaGraphConditionalHandleCreate(&run,
                                                     state.graph,
                                                     limit.has_value() && *limit == 0U ? 0U : 1U,
                                                     cudaGraphCondAssignDefault));
  }
  if (status == cudaSuccess) {
    status = record(
        "cudaGraphConditionalHandleCreate",
        cudaGraphConditionalHandleCreate(&fire, state.graph, 0U, cudaGraphCondAssignDefault));
  }
  cudaGraphNodeParams loop{};
  loop.type = cudaGraphNodeTypeConditional;
  loop.conditional.handle = run;
  loop.conditional.type = cudaGraphCondTypeWhile;
  loop.conditional.size = 1;
  cudaGraphNode_t loop_node{};
  if (status == cudaSuccess) {
    status = record("cudaGraphAddNode",
                    cudaGraphAddNode(&loop_node, state.graph, nullptr, nullptr, 0U, &loop));
  }
  if (auto valid = checked(status, last_api, true); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  const cudaGraph_t iteration = loop.conditional.phGraph_out[0];
  cudaMemsetParams reset{};
  reset.dst = state.result;
  reset.elementSize = 4;
  reset.width = 2;
  reset.height = 1;
  cudaGraphNode_t reset_node{}, check_node{}, gate_node{}, body_node{}, retired_node{}, next_node{};
  status = record("cudaGraphAddMemsetNode",
                  cudaGraphAddMemsetNode(&reset_node, iteration, nullptr, 0U, &reset));
  void* check_arguments[]{&state.result};
  if (status == cudaSuccess) {
    status = record(
        "cudaGraphAddKernelNode",
        add_kernel(
            &check_node, iteration, reset_node, reinterpret_cast<void*>(kernel), check_arguments));
  }
  void* gate_arguments[]{&state.result, &state.device, &fire};
  if (status == cudaSuccess) {
    status = record("cudaGraphAddKernelNode",
                    add_kernel(&gate_node,
                               iteration,
                               check_node,
                               reinterpret_cast<void*>(accept_condition),
                               gate_arguments));
  }
  cudaGraphNodeParams conditional{};
  conditional.type = cudaGraphNodeTypeConditional;
  conditional.conditional.handle = fire;
  conditional.conditional.type = cudaGraphCondTypeIf;
  conditional.conditional.size = 1;
  cudaGraphNode_t conditional_node{};
  if (status == cudaSuccess) {
    status = record(
        "cudaGraphAddNode",
        cudaGraphAddNode(&conditional_node, iteration, &gate_node, nullptr, 1U, &conditional));
  }
  if (auto valid = checked(status, last_api, true); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  const cudaGraph_t accepted = conditional.conditional.phGraph_out[0];
  status = record("cudaGraphAddChildGraphNode",
                  cudaGraphAddChildGraphNode(&body_node, accepted, nullptr, 0U, body));
  if (status == cudaSuccess && copy_policy == GPUResidentCopyPolicy::kRewrite) {
    // The child node owns a clone. On failure, discard this partial controller before
    // instantiation; host replay still owns the original, unmodified captured graph.
    auto replaced = replace_device_copies(body_node, state.test_control.get());
    if (!replaced) {
      return make_unexpected(copy_defect_fallback(
          "could not be replaced by a copy kernel", driver_info, replaced.error().message));
    }
    state.replaced_device_copies = *replaced;
    if (state.test_control) {
      state.test_control->replaced_device_copies.store(static_cast<unsigned>(*replaced));
    }
  }
  void* retire_arguments[]{&state.device};
  if (status == cudaSuccess) {
    status = record("cudaGraphAddKernelNode",
                    add_kernel(&retired_node,
                               accepted,
                               body_node,
                               reinterpret_cast<void*>(retire_activation),
                               retire_arguments));
  }
  std::uint64_t count = limit.value_or(0U);
  bool finite = limit.has_value();
  void* next_arguments[]{&state.device, &count, &finite, &run};
  if (status == cudaSuccess) {
    status = record("cudaGraphAddKernelNode",
                    add_kernel(&next_node,
                               iteration,
                               conditional_node,
                               reinterpret_cast<void*>(continue_running),
                               next_arguments));
  }
  if (status == cudaSuccess) {
    status =
        record("cudaGraphInstantiate", cudaGraphInstantiate(&state.executable, state.graph, 0U));
    // CUDA can reject kernel features (for example dynamic parallelism) only when the body
    // enters a conditional graph. The caller must instantiate the captured host graph before
    // admitting fallback. Preserve unexpected CUDA failures as run errors.
    if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported) {
      static_cast<void>(
          record("cudaGetLastError",
                 cudaGetLastError()));  // retire the handled rejection before host fallback
      return make_unexpected(
          Error{ErrorCode::kNotSupported,
                std::string{"conditional graph (condition or body) rejected by CUDA: "}.append(
                    cudaGetErrorName(status))});
    }
  }
  if (auto valid = checked(status, last_api, true); !valid) {
    return make_unexpected(std::move(valid.error()));
  }
  setup_error.admitted = true;
  return owner;
}

std::size_t RuntimeGPUResidentGraph::replaced_device_copies() const noexcept {
  return impl_->replaced_device_copies;
}

std::unique_ptr<RuntimeGPUResidentWakeRegistration> RuntimeGPUResidentGraph::bind_terminal_wake(
    RuntimeWakeState& wake) {
  return std::make_unique<RuntimeGPUResidentWakeRegistration>(impl_->completion, wake);
}
expected<void, Error> RuntimeGPUResidentGraph::start(cudaStream_t stream) noexcept {
  if (impl_->submitted) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  // Known same-device limitation: cudaFree/cudaFreeHost in another partition or session can
  // synchronize with this persistent graph and wait until it stops. Host unregistration
  // (cudaHostUnregister/cuMemHostUnregister) and device/context-wide synchronization
  // (cudaDeviceSynchronize/cuCtxSynchronize) can also wait for the graph, including Tensor
  // release and teardown in another session. Mapped pinned host memory may span GPUs:
  // cudaFreeHost/cudaHostUnregister can also wait with another GPU current. Preserve ownership
  // fences across every GPU using that allocation. Sharing remains allowed;
  // preallocate/reuse buffers and defer these frees until graph quiescence. Stream-ordered device
  // allocation/free can avoid this dependency where its ownership contract permits it.
  // Known same-device limitation: CUDA lazy loading of a new kernel can require context
  // synchronization and wait until this persistent graph stops. This also affects CUDA work
  // in another partition/session or camera-start code called after wait_until_running().
  // Applications arrange CUDA_MODULE_LOADING=EAGER before CUDA initialization or preload every
  // concurrently needed kernel (cudaFuncGetAttributes/cuModuleGetFunction) before graph launch.
  // Prepare camera/receiver CUDA work before launch; enable production after the startup wait.
  // https://docs.nvidia.com/cuda/archive/12.2.0/cuda-c-programming-guide/lazy-loading.html
  auto status =
      impl_->test_control &&
              impl_->test_control->should_fail(RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch)
          ? cudaErrorLaunchFailure
      : impl_->test_control && impl_->test_control->should_fail(
                                   RuntimeCudaExecutionFailurePoint::kGPUResidentLaunchUnsupported)
          ? cudaErrorNotSupported
          : cudaGraphLaunch(impl_->executable, stream);
  const char* api = "cudaGraphLaunch";
  if (status == cudaSuccess) {
    impl_->submitted = true;
    impl_->stream = stream;
    api = "cudaEventRecord";
    status = cudaEventRecord(impl_->terminal, stream);
    impl_->terminal_recorded = status == cudaSuccess;
    if (status == cudaSuccess) {
      // Queue outside graph capture, once per run. cudaStreamAddCallback documents delivery
      // with an error status on a device fault; do not rely on cudaLaunchHostFunc behavior
      // observed on a particular driver. The callback performs no CUDA operations.
      // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html
      // CUDA may serialize this callback with application host functions. Those functions must
      // never wait for this session's progress: they could delay its terminal wake indefinitely.
      // Direct stop publication remains independent of callback scheduling; release still needs
      // GPU/DMA completion proofs.
      // A successfully registered callback retains only host state until delivery.
      // The partition registration disconnects its wake before session storage can disappear.
      api = "cudaStreamAddCallback";
      status = register_gpu_resident_terminal_callback(
          stream, impl_->completion, &cudaStreamAddCallback);
    }
  }
  return checked(status, api);
}
expected<std::optional<bool>, Error> RuntimeGPUResidentGraph::observe() const noexcept {
  if (!impl_->submitted) {
    return std::optional<bool>{};
  }
  const auto native_failure = [&](cudaError_t status,
                                  const char* api) -> expected<std::optional<bool>, Error> {
    impl_->error_observed = true;
    impl_->context_error_observed = true;
    auto result = checked(status, api);
    try {
      result.error().message.insert(0,
                                    "Context-wide CUDA failure observed at GPU-resident "
                                    "termination; originating stream/operator is unknown: ");
    } catch (...) {
    }
    return make_unexpected(std::move(result.error()));
  };
  const auto notified = impl_->completion->status.load(std::memory_order_acquire);
  if (notified != cudaErrorNotReady && notified != cudaSuccess) {
    return native_failure(notified, "terminal CUDA stream callback");
  }
  auto status =
      impl_->terminal_recorded ? cudaEventQuery(impl_->terminal) : cudaStreamQuery(impl_->stream);
  if (status == cudaErrorNotReady) {
    return std::optional<bool>{};
  }
  if (status != cudaSuccess) {
    return native_failure(status, impl_->terminal_recorded ? "cudaEventQuery" : "cudaStreamQuery");
  }
  impl_->done = true;
  impl_->final_completed = impl_->host->completed;
  if (impl_->host->error != 0U) {
    impl_->error_observed = true;
    return make_unexpected(cuda_condition_error(impl_->name, impl_->host->error));
  }
  if (impl_->host->protocol_error != 0U) {
    impl_->error_observed = true;
    return make_unexpected(cuda_condition_protocol_error(impl_->name));
  }
  return std::optional<bool>{true};
}
bool RuntimeGPUResidentGraph::lazy_module_loading() const noexcept {
  return impl_->lazy_module_loading;
}
void RuntimeGPUResidentGraph::request_stop() noexcept {
  publish_gpu_resident_stop(impl_->host);
  if (impl_->host && impl_->test_control) {
    impl_->test_control->notify_failure_observer(
        RuntimeCudaExecutionObserverPoint::kGPUResidentStopPublished);
  }
}
expected<void, Error> RuntimeGPUResidentGraph::quiesce(std::chrono::milliseconds grace) noexcept {
  if (!impl_->submitted) {
    return {};
  }
  request_stop();
  const auto started = std::chrono::steady_clock::now();
  const auto deadline = started + grace;
  do {
    auto status =
        impl_->terminal_recorded ? cudaEventQuery(impl_->terminal) : cudaStreamQuery(impl_->stream);
    if (status == cudaSuccess) {
      impl_->done = true;
      impl_->final_completed = impl_->host->completed;
      return {};
    }
    if (status != cudaErrorNotReady) {
      return checked(status, impl_->terminal_recorded ? "cudaEventQuery" : "cudaStreamQuery");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  } while (std::chrono::steady_clock::now() < deadline);
  Error error{ErrorCode::kTimeout};
  try {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    error.message = "GPU-resident graph did not quiesce after " + std::to_string(elapsed.count()) +
                    " ms (grace " + std::to_string(grace.count()) + " ms); retain owners";
  } catch (...) {
    error.message.clear();
  }
  return make_unexpected(std::move(error));
}
expected<void, Error> RuntimeGPUResidentGraph::shutdown() noexcept {
  auto& state = *impl_;
  if (!state.claimed_device) {
    return {};
  }
  const ScopedCudaDevice selected{DeviceId{*state.claimed_device}};
  if (!selected.active()) {
    return make_unexpected(selected.error());
  }
  if (auto stopped = quiesce(); !stopped) {
    return stopped;
  }
  state.submitted = false;
  const auto release = [&](auto& handle,
                           RuntimeCudaExecutionFailurePoint point,
                           auto destroy,
                           const char* api) -> expected<void, Error> {
    if (!handle) {
      return {};
    }
    const auto status = state.test_control && state.test_control->should_fail(point)
                            ? cudaErrorUnknown
                            : destroy(handle);
    if (status != cudaSuccess) {
      return checked(status, api);
    }
    handle = nullptr;
    return {};
  };
  if (auto result = release(state.executable,
                            RuntimeCudaExecutionFailurePoint::kGPUResidentExecDestroy,
                            cudaGraphExecDestroy,
                            "cudaGraphExecDestroy");
      !result) {
    return result;
  }
  if (auto result = release(state.graph,
                            RuntimeCudaExecutionFailurePoint::kGPUResidentGraphDestroy,
                            cudaGraphDestroy,
                            "cudaGraphDestroy");
      !result) {
    return result;
  }
  if (auto result = release(state.terminal,
                            RuntimeCudaExecutionFailurePoint::kGPUResidentEventDestroy,
                            cudaEventDestroy,
                            "cudaEventDestroy");
      !result) {
    return result;
  }
  if (auto result = release(
          state.result,
          RuntimeCudaExecutionFailurePoint::kGPUResidentResultFree,
          [](void* memory) { return cudaFree(memory); },
          "cudaFree");
      !result) {
    return result;
  }
  if (auto result = release(
          state.host,
          RuntimeCudaExecutionFailurePoint::kGPUResidentControlFree,
          [](void* memory) { return cudaFreeHost(memory); },
          "cudaFreeHost");
      !result) {
    return result;
  }
  state.device = nullptr;
  state.submitted = false;
  state.terminal_recorded = false;
  const std::lock_guard lock{device_claim_mutex()};
  device_claims().erase(*state.claimed_device);
  state.claimed_device.reset();
  return {};
}
bool RuntimeGPUResidentGraph::error_observed() const noexcept {
  return impl_->error_observed;
}
bool RuntimeGPUResidentGraph::context_error_observed() const noexcept {
  return impl_->context_error_observed;
}
std::uint64_t RuntimeGPUResidentGraph::completed() const noexcept {
  return impl_->done ? impl_->final_completed : 0U;
}
bool RuntimeGPUResidentGraph::started() const noexcept {
  return impl_->submitted;
}
}  // namespace holoscan::detail
