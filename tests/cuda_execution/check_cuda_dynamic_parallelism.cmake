# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Compile AND device-link the same CUDA dynamic-parallelism operation used by the
# two characterization executables. No GPU or executable invocation is required.
# In particular, some aarch64 CUDA 13 toolchains cannot resolve the CDP2 runtime
# symbols for sm_87. Ordinary GPU-resident graph tests do not require CDP.
function(holoscan_check_cuda_dynamic_parallelism output)
    # Cross builds may ordinarily probe static libraries; this check requires the
    # final device link. Do not cache the answer across toolkit/architecture changes.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    try_compile(_cdp_supported
        SOURCE_FROM_CONTENT cdp.cu [[
__global__ void child() {}
__global__ void parent() { child<<<1, 1>>>(); }
int main() { parent<<<1, 1>>>(); }
]]
        CMAKE_FLAGS
            "-DCMAKE_CUDA_ARCHITECTURES:STRING=${CMAKE_CUDA_ARCHITECTURES}"
            "-DCMAKE_CUDA_SEPARABLE_COMPILATION:BOOL=ON"
            "-DCMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS:BOOL=ON"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        NO_CACHE
        LOG_DESCRIPTION "CUDA dynamic-parallelism characterization device-link support"
    )
    set(${output} "${_cdp_supported}" PARENT_SCOPE)
endfunction()
