# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(holoscan_descriptor_tensor_schema LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    include("${CMAKE_CURRENT_LIST_DIR}/CMakeLists.min.txt")
    return()
endif()

holoscan_add_flatbuffer_schema(
    TARGET descriptor_tensor_schema_generated
    SCHEMA descriptor_frame.fbs
    MAX_SERIALIZED_SIZE 512
)
add_executable(descriptor_tensor_schema descriptor_tensor_schema.cpp)
target_compile_features(descriptor_tensor_schema PRIVATE cxx_std_20)
target_link_libraries(descriptor_tensor_schema
    PRIVATE holoscan::core descriptor_tensor_schema_generated)
set_target_properties(descriptor_tensor_schema PROPERTIES CXX_EXTENSIONS OFF)

if(COMMAND holoscan_configure_example_install)
    holoscan_configure_example_install(descriptor_tensor_schema)
endif()

if(BUILD_TESTING)
    add_test(NAME EXAMPLE_CPP_DESCRIPTOR_TENSOR_SCHEMA_TEST COMMAND descriptor_tensor_schema)
    set_tests_properties(EXAMPLE_CPP_DESCRIPTOR_TENSOR_SCHEMA_TEST
        PROPERTIES
            PASS_REGULAR_EXPRESSION
                "descriptor_tensor_schema: received one DescriptorFrameT sample"
            LABELS "examples;schema;tensor;third-party"
            TIMEOUT 30)
endif()

install(TARGETS descriptor_tensor_schema
    RUNTIME DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/flatbuffer_schemas/descriptor_tensor_schema/cpp"
    COMPONENT holoscan-core-examples
)
install(FILES descriptor_frame.fbs
    DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/flatbuffer_schemas/descriptor_tensor_schema/cpp"
    COMPONENT holoscan-core-examples
)

holoscan_require_example_contract_evidence()
