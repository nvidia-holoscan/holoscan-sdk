# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The shared example helper is on CMAKE_MODULE_PATH in the SDK build and ships next to
# holoscan-config.cmake in an installed SDK.
if(DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
    include(HoloscanExampleInstall)
else()
    include("${holoscan_DIR}/HoloscanExampleInstall.cmake")
endif()

# The Vision provider target exists only in the SDK build, where it is defined after examples.
set(_vision_python_depends)
if(DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
    set(_vision_python_depends DEPENDS holoscan_vision_python)
endif()

holoscan_add_python_example(
    NAME vision_pipeline
    SCRIPT vision_pipeline.py
    TEST_NAME VISION_PIPELINE_PYTHON_EXAMPLE
    LABELS vision examples python
    INSTALL_DESTINATION "${HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR}/vision_pipeline/python"
    INSTALL_COMPONENT ${HOLOSCAN_VISION_EXAMPLES_INSTALL_COMPONENT}
    ${_vision_python_depends}
)

if(BUILD_TESTING)
    set_tests_properties(VISION_PIPELINE_PYTHON_EXAMPLE PROPERTIES
        PASS_REGULAR_EXPRESSION "vision_pipeline_python: image and detection branches passed"
        SKIP_RETURN_CODE 77
        RESOURCE_LOCK "vision-pipeline-example-gpu")
endif()

holoscan_require_example_contract_evidence()
