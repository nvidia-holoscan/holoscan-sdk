/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// This non-installed diagnostic TU intentionally uses the full CPython API. No nanobind types,
// bridge layouts, or compatibility constants cross its plain-bool boundary. The surrounding
// provider fixture uses the ordinary STABLE_ABI compilation; this probe is not an abi3 claim.
#ifdef Py_LIMITED_API
#undef Py_LIMITED_API
#endif
#include <Python.h>

bool bridge_test_gil_held() noexcept {
  return PyGILState_Check() != 0;
}
