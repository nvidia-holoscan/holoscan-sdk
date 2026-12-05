# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

macro(holoscan_inference_configure_python_example)
    if(DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
        set(_inference_python_examples "${HOLOSCAN_BUILD_PYTHON}")
        set(_inference_python_path "${HOLOSCAN_PYTHON_MODULE_ROOT}")
    else()
        set(_inference_python_default OFF)
        if(holoscan_PYTHON_PACKAGE_DIR)
            set(_inference_python_default ON)
        endif()
        option(HOLOSCAN_BUILD_PYTHON_EXAMPLES "Build the Python examples"
            "${_inference_python_default}")
        set(_inference_python_examples "${HOLOSCAN_BUILD_PYTHON_EXAMPLES}")
        set(_inference_python_path "${holoscan_PYTHON_PACKAGE_DIR}")
    endif()

    if(_inference_python_examples)
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        add_custom_target(python_holoinfer_example ALL
            SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/python/holoinfer_example.py")
        if(DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
            add_dependencies(python_holoinfer_example holoscan_inference_python)
            set_property(GLOBAL APPEND PROPERTY
                HOLOSCAN_PYTHON_EXAMPLE_TARGETS python_holoinfer_example)
        elseif(NOT _inference_python_path)
            message(FATAL_ERROR "The selected SDK does not provide Python bindings")
        endif()
    endif()
endmacro()

function(holoscan_inference_add_example_test config_file)
    get_filename_component(config_name "${config_file}" NAME_WE)
    set(test_name "HoloscanInferenceExample.${config_name}")

    add_test(NAME "${test_name}"
        COMMAND $<TARGET_FILE:holoinfer_example>
            --config "${CMAKE_CURRENT_SOURCE_DIR}/configs/${config_file}"
            --ticks 2
    )
    set_tests_properties("${test_name}"
        PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            LABELS "examples;inference"
            RESOURCE_LOCK "holoinfer-example-gpu"
            TIMEOUT 120
    )

    if(_inference_python_examples)
        set(python_test_name "HoloscanInferenceExamplePython.${config_name}")
        add_test(NAME "${python_test_name}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "PYTHONPATH=${_inference_python_path}"
                "PYTHONUNBUFFERED=1"
                "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/python/holoinfer_example.py"
                --config "${CMAKE_CURRENT_SOURCE_DIR}/configs/${config_file}"
                --ticks 2
        )
        set_tests_properties("${python_test_name}" PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            LABELS "examples;inference;python"
            RESOURCE_LOCK "holoinfer-example-gpu"
            TIMEOUT 120
            FAIL_REGULAR_EXPRESSION "Fatal Python error"
        )
    endif()
endfunction()
