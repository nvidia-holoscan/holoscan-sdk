# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The production module does not expose the test drivers as Python attributes."""

import holoscan._core as core


def test_session_test_drivers_are_absent_from_production_python_namespace():
    for name in (
        "_test_mark_python_exit_started",
        "_test_hold_live_session_registry",
        "_test_wait_for_existing_session_retirements",
    ):
        assert not hasattr(core, name), name
