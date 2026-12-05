# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(GoogleTest)

add_library(interprocess_test_operators STATIC
    interprocess_test_operators.cpp
)
holoscan_configure_test_clang_tidy(interprocess_test_operators)
holoscan_apply_logging_policy(interprocess_test_operators)

target_include_directories(interprocess_test_operators
    PRIVATE
        ${holoscan_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(interprocess_test_operators
    PRIVATE
        holoscan::core
)

# The private compiler substrate deliberately has no exported or installed ABI.
# Compile the cold-path lowering and planner sources into the conformance target
# so adversarial tests exercise the exact source-tree seams without making those
# seams public.
add_executable(compile_test
    $<TARGET_OBJECTS:holoscan_compiler_private_objects>
    $<TARGET_OBJECTS:holoscan_lifecycle_plan_private_objects>
    test_compile.cpp
    test_compile_completeness.cpp
    test_compile_continuation.cpp
    test_compile_condition_artifact.cpp
    test_compile_deployment.cpp
    test_compile_imported_topic_device.cpp
    test_compile_derivation_diagnostics.cpp
    test_compile_green_context_authoring.cpp
    test_endpoint_catalog.cpp
    test_compile_lifecycle.cpp
    test_compile_lowering.cpp
    test_compile_parameters.cpp
    test_compile_partition_authoring.cpp
    test_compile_partition_instances.cpp
    artifact_test_support.cpp
    physical_plan_test_support.cpp
    test_compile_physical_plan.cpp
    test_compile_physical_plan_artifact.cpp
    test_compile_physical_plan_tensor.cpp
    test_compile_physical_plan_validation.cpp
    test_compile_port_contract_validation.cpp
    test_compile_tensor_alternatives.cpp
    test_compile_tensor_preservation.cpp
    test_compile_tensor_axis_layout.cpp
    test_compile_schema_field_constraints.cpp
    test_compile_tensor_lifecycle_facts.cpp
    test_compile_process_placement.cpp
    test_compile_rate.cpp
    test_compile_temporal.cpp
    test_compile_default_contract.cpp
    test_compile_default_clock.cpp
    test_resolved_defaults.cpp
    test_cuda_graph_region_lowering.cpp
    test_cuda_graph_execution_lowering.cpp
    test_compile_tensor_byte_span_derivation.cpp
    test_compile_tensor_byte_span_projection.cpp
    test_compile_tensor_memory_kind_derivation.cpp
    test_compile_tensor_dtype_derivation.cpp
    test_compile_memory_kind_boolean_diagnostics.cpp
    test_execution_plan_contracts.cpp
    test_execution_plan_identity.cpp
    test_execution_plan_lookup.cpp
    test_foreign_operator_compile.cpp
    test_plan_lowering_diagnostic.cpp
    test_plan_record_contracts.cpp
    test_interprocess_partition_boundary.cpp
    test_execution_plan.cpp
    test_partition_environment.cpp
    test_partitioning.cpp
    test_profile_admission.cpp
    ../runtime/test_runtime_package_capability.cpp
    ../common/allocation_counter.cpp
)
holoscan_configure_test_clang_tidy(compile_test)
holoscan_test_precompile_headers(compile_test
    <gtest/gtest.h>
    <holoscan/core/compile.hpp>
    [["compiler/execution_plan_state.hpp"]]
)
holoscan_apply_logging_policy(compile_test)

target_include_directories(compile_test
    PRIVATE
        ${holoscan_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
)

set(compiler_artifact_golden_dir
    "${CMAKE_CURRENT_BINARY_DIR}/testdata")
file(MAKE_DIRECTORY "${compiler_artifact_golden_dir}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/zero_binding_tensor_graph.v14.normalized.json"
    "${compiler_artifact_golden_dir}/zero_binding_tensor_graph.v14.normalized.json"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/green_context_partitions.v14.normalized.json"
    "${compiler_artifact_golden_dir}/green_context_partitions.v14.normalized.json"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/cuda_graph_declaration.v14.normalized.json"
    "${compiler_artifact_golden_dir}/cuda_graph_declaration.v14.normalized.json"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/lifecycle_on_each_inverse_rate_horizons.v14.normalized.json"
    "${compiler_artifact_golden_dir}/lifecycle_on_each_inverse_rate_horizons.v14.normalized.json"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/port_contract_lifecycle.v14.normalized.json"
    "${compiler_artifact_golden_dir}/port_contract_lifecycle.v14.normalized.json"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/tensor_byte_span_derivation.v2.json"
    "${compiler_artifact_golden_dir}/tensor_byte_span_derivation.v2.json"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/testdata/condition_receiver_forms.v14.normalized.json"
    "${compiler_artifact_golden_dir}/condition_receiver_forms.v14.normalized.json"
    COPYONLY
)
target_compile_definitions(compile_test
    PRIVATE
        HOLOSCAN_COMPILER_TEST_DATA_DIR="${compiler_artifact_golden_dir}"
)

target_link_libraries(compile_test
    PRIVATE
        holoscan::core
        holoscan::schema
        holoscan::sensor_io
        interprocess_test_operators
        prepared_descriptor_schema_generated
        GTest::gtest_main
)

gtest_discover_tests(compile_test
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX COMPILE.
    WORKING_DIRECTORY ${holoscan_BINARY_DIR}
)

# Real provider declarations qualify their own populated artifact without adding
# mandatory adapters to the Core compiler conformance target.
if(TARGET holoscan::essential AND TARGET holoscan::rdma_readiness)
    add_executable(readiness_artifact_test
        $<TARGET_OBJECTS:holoscan_compiler_private_objects>
        $<TARGET_OBJECTS:holoscan_lifecycle_plan_private_objects>
        test_compile_readiness_artifact.cpp
        artifact_test_support.cpp
    )
    holoscan_configure_test_clang_tidy(readiness_artifact_test)
    holoscan_test_precompile_headers(readiness_artifact_test
        <gtest/gtest.h>
        <holoscan/core/compile.hpp>
        [["compiler/execution_plan_state.hpp"]]
    )
    holoscan_apply_logging_policy(readiness_artifact_test)
    target_include_directories(readiness_artifact_test PRIVATE
        ${holoscan_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_compile_definitions(readiness_artifact_test PRIVATE
        HOLOSCAN_COMPILER_TEST_DATA_DIR="${compiler_artifact_golden_dir}"
    )
    target_link_libraries(readiness_artifact_test PRIVATE
        holoscan::core
        holoscan::essential
        holoscan::rdma_readiness
        GTest::gtest_main
    )
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/testdata/external_readiness_bindings.v14.normalized.json"
        "${compiler_artifact_golden_dir}/external_readiness_bindings.v14.normalized.json"
        COPYONLY
    )
    gtest_discover_tests(readiness_artifact_test
        DISCOVERY_MODE PRE_TEST
        TEST_PREFIX READINESS_ARTIFACT.
        WORKING_DIRECTORY ${holoscan_BINARY_DIR}
    )
endif()

# The accepted-plan warning must remain visible with an inherited logger override.
foreach(logger_environment IN ITEMS OFF ERROR CRITICAL)
    add_test(NAME COMPILE.diagnostic_logger_fixture_isolation_${logger_environment}
        COMMAND ${CMAKE_COMMAND} -E env
            "HOLOSCAN_LOG_LEVEL=${logger_environment}"
            "HOLOSCAN_LOG_FORMAT=inherited: %v"
            $<TARGET_FILE:compile_test>
            "--gtest_filter=CompilePredicatePlan.RecordsExactResultAndOwnedTypeErasureAdmissionFacts"
            --gtest_shuffle --gtest_repeat=10
        WORKING_DIRECTORY ${holoscan_BINARY_DIR}
    )
endforeach()

# Exercise the removed-selector contract in genuinely fresh processes. The
# probe deliberately does not mutate its own environment; the CMake driver
# launches one default case and multiple value-independent rejection cases.
add_executable(partition_environment_process_probe
    $<TARGET_OBJECTS:holoscan_compiler_private_objects>
    partition_environment_process_probe.cpp
)
holoscan_configure_test_clang_tidy(partition_environment_process_probe)
holoscan_apply_logging_policy(partition_environment_process_probe)

target_include_directories(partition_environment_process_probe
    PRIVATE
        ${holoscan_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(partition_environment_process_probe
    PRIVATE
        holoscan::core
        interprocess_test_operators
)

# REQ: COMPILE-068
add_test(NAME COMPILE.PartitionEnvironmentFreshProcessTest.ExactSelectorCases
    COMMAND ${CMAKE_COMMAND}
        "-DHOLOSCAN_PARTITION_ENVIRONMENT_PROBE=$<TARGET_FILE:partition_environment_process_probe>"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_partition_environment_fresh_process.cmake
)
set_tests_properties(COMPILE.PartitionEnvironmentFreshProcessTest.ExactSelectorCases
    PROPERTIES
        LABELS "ea2;compile;partitioning;environment"
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # REQ: RUNTIME-057
    add_test(NAME COMPILE.PublicationCoordinateTest.CrossProcessDefaultClockIsWithdrawn
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-publication-coordinate
    )
    add_test(NAME COMPILE.PublicationCoordinateTest.ProcessLocalDefaultClockIsRetained
        COMMAND $<TARGET_FILE:partition_environment_process_probe> local-publication-coordinate
    )
    set_tests_properties(
        COMPILE.PublicationCoordinateTest.CrossProcessDefaultClockIsWithdrawn
        COMPILE.PublicationCoordinateTest.ProcessLocalDefaultClockIsRetained
        PROPERTIES
            LABELS "compile;runtime;clock;interprocess"
            TIMEOUT 30
    )

    # REQ: COMPILE-068
    add_test(NAME COMPILE.PartitionEnvironmentFreshProcessTest.WorkerRuntimePoison
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-default
    )
    set_tests_properties(COMPILE.PartitionEnvironmentFreshProcessTest.WorkerRuntimePoison
        PROPERTIES
            LABELS "ea2;compile;partitioning;environment;interprocess"
            TIMEOUT 30
    )

    # REQ: CHAN-085
    add_test(NAME COMPILE.InterprocessPartitionBoundaryTest.CoalescedFanoutCrossesExecBoundary
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-fanout
    )
    set_tests_properties(COMPILE.InterprocessPartitionBoundaryTest.CoalescedFanoutCrossesExecBoundary
        PROPERTIES
            LABELS "compile;channel;interprocess;fanout"
            TIMEOUT 30
    )

    # REQ: CHAN-093
    add_test(NAME COMPILE.InterprocessPartitionBoundaryTest.DirectTensorLoanCrossesExecBoundary
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-tensor
    )
    set_tests_properties(COMPILE.InterprocessPartitionBoundaryTest.DirectTensorLoanCrossesExecBoundary
        PROPERTIES
            LABELS "compile;channel;interprocess;tensor"
    )

    # REQ: CHAN-093
    add_test(NAME COMPILE.InterprocessPartitionBoundaryTest.DirectPinnedTensorLoanCrossesExecBoundary
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-pinned-tensor
    )
    set_tests_properties(COMPILE.InterprocessPartitionBoundaryTest.DirectPinnedTensorLoanCrossesExecBoundary
        PROPERTIES
            LABELS "compile;channel;interprocess;tensor;cuda"
    )

    # REQ: CHAN-093
    add_test(NAME COMPILE.InterprocessPartitionBoundaryTest.DirectCudaTensorLoanCrossesExecBoundary
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-device-tensor
    )
    set_tests_properties(COMPILE.InterprocessPartitionBoundaryTest.DirectCudaTensorLoanCrossesExecBoundary
        PROPERTIES
            LABELS "compile;channel;interprocess;tensor;cuda"
    )

    # REQ: CHAN-093
    add_test(NAME COMPILE.InterprocessPartitionBoundaryTest.DirectCudaTensorLoanCrossesExecBoundaryNonzeroDevice
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-device-tensor-nonzero
    )
    set_tests_properties(COMPILE.InterprocessPartitionBoundaryTest.DirectCudaTensorLoanCrossesExecBoundaryNonzeroDevice
        PROPERTIES
            LABELS "compile;channel;interprocess;tensor;cuda"
            SKIP_REGULAR_EXPRESSION "SKIP: independent-process CUDA Tensor test requires GPU ordinal 1"
    )

    # REQ: CHAN-093
    add_test(NAME COMPILE.InterprocessPartitionBoundaryTest.DirectHostTensorLoanCrossesExecBoundaryNonzeroAmbientDevice
        COMMAND $<TARGET_FILE:partition_environment_process_probe> worker-host-tensor-nonzero-ambient
    )
    set_tests_properties(COMPILE.InterprocessPartitionBoundaryTest.DirectHostTensorLoanCrossesExecBoundaryNonzeroAmbientDevice
        PROPERTIES
            LABELS "compile;channel;interprocess;tensor;cuda"
            SKIP_REGULAR_EXPRESSION "SKIP: independent-process CUDA Tensor test requires GPU ordinal 1"
    )
endif()

# Exercise HSDK5-015's final-plan interprocess lowering under the production
# source-chain cover. The test remains compiler-side plan evidence.
add_test(
    NAME holoscan_channel_partition_parity_source_chain_interprocess_locality
    COMMAND $<TARGET_FILE:compile_test>
        --gtest_filter=InterprocessPartitionBoundaryTest.AcceptedCoverPreservesLocalityAndLogicalEdgeIdentity
)
set_tests_properties(
    holoscan_channel_partition_parity_source_chain_interprocess_locality
    PROPERTIES
        LABELS "ea2;compile;channel;partition-parity;interprocess"
)

add_test(NAME COMPILE_PURITY.no_forbidden_mutation_calls
    COMMAND ${CMAKE_COMMAND}
        "-DHOLOSCAN_SOURCE_DIR=${holoscan_SOURCE_DIR}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_compile_purity.cmake
)
set_tests_properties(COMPILE_PURITY.no_forbidden_mutation_calls
    PROPERTIES
        LABELS "compile;purity;structural"
)
