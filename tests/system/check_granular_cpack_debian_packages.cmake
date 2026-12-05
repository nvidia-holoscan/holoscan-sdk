# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(required_variable IN ITEMS
        HOLOSCAN_CPACK_COMMAND
        HOLOSCAN_CPACK_CONFIG
        HOLOSCAN_DPKG_DEB_COMMAND
        HOLOSCAN_META_DEB_SCRIPT
        HOLOSCAN_INSTALL_LIB_DIR
        HOLOSCAN_THIRD_PARTY_INCLUDE_DIR
        HOLOSCAN_THIRD_PARTY_INSTALL_LIB_DIR
        HOLOSCAN_THIRD_PARTY_INSTALL_CMAKE_DIR
        HOLOSCAN_THIRD_PARTY_INSTALL_BIN_DIR
        HOLOSCAN_PACKAGE_VERSION
        HOLOSCAN_CPACK_WORK_DIR)
    if(NOT DEFINED ${required_variable} OR "${${required_variable}}" STREQUAL "")
        message(FATAL_ERROR "${required_variable} must be provided")
    endif()
endforeach()

if(NOT EXISTS "${HOLOSCAN_CPACK_CONFIG}")
    message(FATAL_ERROR "Missing CPack configuration: ${HOLOSCAN_CPACK_CONFIG}")
endif()
function(get_debian_field package_file field output_variable)
    execute_process(
        COMMAND "${HOLOSCAN_DPKG_DEB_COMMAND}" --field "${package_file}" "${field}"
        RESULT_VARIABLE field_result
        OUTPUT_VARIABLE field_value
        ERROR_VARIABLE field_error
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT field_result EQUAL 0)
        message(FATAL_ERROR "Unable to read ${field} from ${package_file}: ${field_error}")
    endif()
    set(${output_variable} "${field_value}" PARENT_SCOPE)
endfunction()

function(require_package_path package_contents package_name required_path)
    string(FIND "${package_contents}" "${required_path}" required_path_index)
    if(required_path_index EQUAL -1)
        message(FATAL_ERROR "${package_name} is missing required path: ${required_path}")
    endif()
endfunction()

function(forbid_package_path package_contents package_name forbidden_path)
    string(FIND "${package_contents}" "${forbidden_path}" forbidden_path_index)
    if(NOT forbidden_path_index EQUAL -1)
        message(FATAL_ERROR "${package_name} must not contain: ${forbidden_path}")
    endif()
endfunction()

function(check_python_provider_header_ownership package_contents package_name)
    # Native Debian excludes Python components. Only the compatibility-independent constructor
    # capsule belongs here; nanobind bridges ship with their exact Python build envelope.
    foreach(provider_header IN ITEMS binding_services_compatibility.hpp bridge_capsule.hpp
            resource_binding.hpp callback_binding.hpp rdma_binding.hpp)
        forbid_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_INCLUDE_DIR}/holoscan/python/${provider_header}")
    endforeach()
    if(package_name STREQUAL "holoscan-core")
        require_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_INCLUDE_DIR}/holoscan/python/constructor_handle_capsule.hpp")
    else()
        forbid_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_INCLUDE_DIR}/holoscan/python/")
    endif()
endfunction()

file(REMOVE_RECURSE "${HOLOSCAN_CPACK_WORK_DIR}")
set(payload_dir "${HOLOSCAN_CPACK_WORK_DIR}/payloads")
execute_process(
    COMMAND "${HOLOSCAN_CPACK_COMMAND}"
        --config "${HOLOSCAN_CPACK_CONFIG}"
        -G DEB
        -B "${payload_dir}"
    RESULT_VARIABLE cpack_result
    OUTPUT_VARIABLE cpack_output
    ERROR_VARIABLE cpack_error
)
if(NOT cpack_result EQUAL 0)
    message(FATAL_ERROR
        "Granular CPack Debian generation failed with exit code ${cpack_result}:\n"
        "${cpack_output}\n${cpack_error}")
endif()

# REQ: OPERATOR-083
# REQ: OPERATOR-090
set(expected_package_names holoscan-core holoscan-essential holoscan-rdma-readiness)
if(HOLOSCAN_BUILD_VISION)
    list(APPEND expected_package_names holoscan-vision)
endif()
if(HOLOSCAN_BUILD_INFERENCE)
    list(APPEND expected_package_names holoscan-inference)
endif()
if(HOLOSCAN_BUILD_VISUALIZATION)
    list(APPEND expected_package_names holoscan-visualization)
endif()

file(GLOB payload_packages "${payload_dir}/*.deb")
list(LENGTH payload_packages payload_package_count)
list(LENGTH expected_package_names expected_package_count)
if(NOT payload_package_count EQUAL expected_package_count)
    message(FATAL_ERROR
        "Expected ${expected_package_count} granular Debian packages, found "
        "${payload_package_count}: ${payload_packages}")
endif()

set(found_package_names)
foreach(payload_package IN LISTS payload_packages)
    get_debian_field("${payload_package}" Package package_name)
    get_debian_field("${payload_package}" Version package_version)
    get_debian_field("${payload_package}" Depends package_dependencies)
    get_debian_field("${payload_package}" Recommends package_recommendations)

    list(FIND expected_package_names "${package_name}" expected_package_index)
    if(expected_package_index EQUAL -1)
        message(FATAL_ERROR "Unexpected granular package '${package_name}': ${payload_package}")
    endif()
    list(FIND found_package_names "${package_name}" duplicate_package_index)
    if(NOT duplicate_package_index EQUAL -1)
        message(FATAL_ERROR "Duplicate granular package: ${package_name}")
    endif()
    list(APPEND found_package_names "${package_name}")

    if(NOT package_version STREQUAL HOLOSCAN_PACKAGE_VERSION)
        message(FATAL_ERROR
            "${package_name} has version ${package_version}; expected ${HOLOSCAN_PACKAGE_VERSION}")
    endif()

    execute_process(
        COMMAND "${HOLOSCAN_DPKG_DEB_COMMAND}" --contents "${payload_package}"
        RESULT_VARIABLE contents_result
        OUTPUT_VARIABLE package_contents
        ERROR_VARIABLE contents_error
    )
    if(NOT contents_result EQUAL 0)
        message(FATAL_ERROR "Unable to inspect ${payload_package}: ${contents_error}")
    endif()
    if(package_contents MATCHES "\\./opt/nvidia/holoscan")
        message(FATAL_ERROR "${package_name} retains a legacy /opt/nvidia/holoscan payload")
    endif()
    if(package_contents MATCHES "\\./usr/lib/python[0-9][^/]*/(site|dist)-packages/holoscan")
        message(FATAL_ERROR "${package_name} includes version-specific Python bindings")
    endif()
    check_python_provider_header_ownership("${package_contents}" "${package_name}")
    forbid_package_path("${package_contents}" "${package_name}" "/holoscan/examples")
    forbid_package_path("${package_contents}" "${package_name}" "./usr/LICENSE.txt")
    if(NOT package_name STREQUAL "holoscan-visualization" AND package_recommendations)
        message(FATAL_ERROR
            "${package_name} inherits unexpected recommendations: ${package_recommendations}")
    endif()

    if(package_name STREQUAL "holoscan-core")
        if(NOT package_dependencies MATCHES "libexpected-dev \\(>= 1\\.1\\.0\\)")
            message(FATAL_ERROR "Core lacks the compatible libexpected-dev dependency")
        endif()
        forbid_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_INCLUDE_DIR}/tl/")
        forbid_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/tl-expected/")
        foreach(private_path IN ITEMS
                "fmt/format.h"
                "dlpack/dlpack.h"
                "flatbuffers/flatbuffers.h"
                "nvtx3/nvtx3.hpp")
            require_package_path("${package_contents}" "${package_name}"
                "./usr/${HOLOSCAN_THIRD_PARTY_INCLUDE_DIR}/${private_path}")
        endforeach()
        require_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_THIRD_PARTY_INSTALL_BIN_DIR}/flatc")
        foreach(private_package IN ITEMS fmt dlpack flatbuffers nvtx3)
            require_package_path("${package_contents}" "${package_name}"
                "./usr/${HOLOSCAN_THIRD_PARTY_INSTALL_CMAKE_DIR}/${private_package}/")
        endforeach()
        forbid_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_THIRD_PARTY_INSTALL_LIB_DIR}/cmake/")
        foreach(public_path IN ITEMS
                "./usr/include/fmt/"
                "./usr/include/dlpack/"
                "./usr/include/flatbuffers/"
                "./usr/include/nvtx3/"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/fmt/"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/dlpack/"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/flatbuffers/"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/nvtx3/"
                "./usr/bin/flatc")
            forbid_package_path("${package_contents}" "${package_name}" "${public_path}")
        endforeach()
        if(HOLOSCAN_BUILD_SHARED_LIBS)
            foreach(spdlog_path IN ITEMS
                    "./usr/include/spdlog/"
                    "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/spdlog/")
                forbid_package_path("${package_contents}" "${package_name}" "${spdlog_path}")
            endforeach()
        endif()
        foreach(testing_path IN ITEMS
                "./usr/${HOLOSCAN_INSTALL_INCLUDE_DIR}/holoscan/testing/operator_test_harness.hpp"
                "./usr/${HOLOSCAN_INSTALL_INCLUDE_DIR}/holoscan/holoscan_testing_export.h"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/libholoscan_testing"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/holoscan/holoscan-testing-targets.cmake")
            if(HOLOSCAN_BUILD_TESTING_LIBRARY)
                require_package_path("${package_contents}" "${package_name}" "${testing_path}")
            else()
                forbid_package_path("${package_contents}" "${package_name}" "${testing_path}")
            endif()
        endforeach()
        foreach(private_header IN ITEMS controlled_clock_run.hpp runtime_fixture_observation.hpp)
            forbid_package_path("${package_contents}" "${package_name}" "${private_header}")
        endforeach()
        if(package_dependencies MATCHES "holoscan-testing")
            message(FATAL_ERROR "Core must not depend on a separate testing package")
        endif()
        require_package_path("${package_contents}" "${package_name}"
            "./usr/bin/download_ngc_data")
        require_package_path("${package_contents}" "${package_name}"
            "./usr/include/holoscan/holoscan.hpp")
        require_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/holoscan/holoscan-config.cmake")
        require_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/iceoryx2-cxx/iceoryx2-cxxConfig.cmake")
        # Visualization operator libraries (one entry per operator) ship in holoscan-visualization.
        foreach(visualization_operator_library IN ITEMS
                libholoscan_op_holoviz.so
                libholoscan_op_direct_display.so
                libholoscan_op_window_display.so
                libholoscan_op_fullscreen_window_display.so
                libholoscan_op_imgui.so
                libholoscan_op_compositor.so)
            forbid_package_path("${package_contents}" "${package_name}"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/${visualization_operator_library}")
        endforeach()
        foreach(optional_payload IN ITEMS
                "/libholoscan_essential" "/libholoscan_rdma_readiness"
                "/holoscan/essential/fd_readiness.hpp" "/holoscan/essential/fd_run_bindings.hpp"
                "/holoscan/essential/rdma_readiness.hpp")
            forbid_package_path("${package_contents}" "${package_name}" "${optional_payload}")
        endforeach()
        if(package_dependencies MATCHES "ibverbs|libnl")
            message(FATAL_ERROR "Core must not acquire optional RDMA dependencies")
        endif()
    elseif(package_name STREQUAL "holoscan-essential" OR
            package_name STREQUAL "holoscan-rdma-readiness")
        string(FIND "${package_dependencies}"
            "holoscan-core (>= ${HOLOSCAN_PACKAGE_VERSION}~), holoscan-core (<< ${HOLOSCAN_PACKAGE_VERSION}.1~)" core_dependency_index)
        if(core_dependency_index EQUAL -1)
            message(FATAL_ERROR "${package_name} lacks its core release dependency: ${package_dependencies}")
        endif()
        if(package_name STREQUAL "holoscan-essential")
            set(module essential)
            set(public_header fd_readiness)
            require_package_path("${package_contents}" "${package_name}"
                "./usr/include/holoscan/essential/fd_run_bindings.hpp")
        else()
            set(module rdma_readiness)
            set(public_header rdma_readiness)
        endif()
        string(REPLACE "_" "-" target_module "${module}")
        foreach(required_path IN ITEMS
                "./usr/include/holoscan/essential/${public_header}.hpp"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/libholoscan_${module}"
                "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/holoscan/holoscan-${target_module}-targets.cmake")
            require_package_path("${package_contents}" "${package_name}" "${required_path}")
        endforeach()
        forbid_package_path("${package_contents}" "${package_name}"
            "./usr/include/holoscan/python/")
        if(package_dependencies MATCHES "ibverbs|libnl|pkg-config")
            message(FATAL_ERROR "${package_name} unexpectedly requires a runtime verbs installation")
        endif()
    elseif(package_name STREQUAL "holoscan-vision")
        set(vision_extract_dir "${HOLOSCAN_CPACK_WORK_DIR}/vision-extract")
        execute_process(
            COMMAND "${HOLOSCAN_DPKG_DEB_COMMAND}" --extract "${payload_package}" "${vision_extract_dir}"
            RESULT_VARIABLE vision_extract_result
        )
        if(NOT vision_extract_result EQUAL 0)
            message(FATAL_ERROR "Cannot extract ${package_name} for CV-CUDA namelink validation")
        endif()
        foreach(stem IN ITEMS libcvcuda libnvcv_types)
            set(link "${vision_extract_dir}/usr/${HOLOSCAN_INSTALL_LIB_DIR}/holoscan/cvcuda/${stem}.so")
            if(NOT IS_SYMLINK "${link}" OR NOT EXISTS "${link}")
                message(FATAL_ERROR "${package_name} is missing a working CV-CUDA namelink: ${stem}.so")
            endif()
            file(READ_SYMLINK "${link}" link_target)
            if(NOT link_target STREQUAL "${stem}.so.0")
                message(FATAL_ERROR "${package_name} has an unexpected CV-CUDA namelink: ${link_target}")
            endif()
        endforeach()
        require_package_path("${package_contents}" "${package_name}"
            "./usr/include/holoscan/vision/vision_types.hpp")
        require_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/holoscan/holoscan-vision-targets.cmake")
        require_package_path("${package_contents}" "${package_name}"
            "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/cmake/holoscan/holoscan-vision-config.cmake")
        string(FIND "${package_dependencies}"
            "holoscan-core (>= ${HOLOSCAN_PACKAGE_VERSION}~), holoscan-core (<< ${HOLOSCAN_PACKAGE_VERSION}.1~)" core_dependency_index)
        if(core_dependency_index EQUAL -1)
            message(FATAL_ERROR "${package_name} lacks its core release dependency: ${package_dependencies}")
        endif()
        if(package_dependencies MATCHES "libcvcuda0")
            message(FATAL_ERROR "${package_name} must bundle, not depend on, CV-CUDA: ${package_dependencies}")
        endif()
    elseif(package_name STREQUAL "holoscan-inference")
        string(FIND "${package_dependencies}"
            "holoscan-core (>= ${HOLOSCAN_PACKAGE_VERSION}~), holoscan-core (<< ${HOLOSCAN_PACKAGE_VERSION}.1~)" core_dependency_index)
        if(core_dependency_index EQUAL -1)
            message(FATAL_ERROR "${package_name} lacks its core release dependency: ${package_dependencies}")
        endif()
        foreach(inference_dependency IN ITEMS
                "libnvinfer10 (>= 10.13)" "libnvinfer-plugin10 (>= 10.13)"
                "libnvonnxparsers10 (>= 10.13)")
            string(FIND "${package_dependencies}" "${inference_dependency}"
                inference_dependency_index)
            if(inference_dependency_index EQUAL -1)
                message(FATAL_ERROR
                    "${package_name} lacks the ${inference_dependency} dependency: "
                    "${package_dependencies}")
            endif()
        endforeach()
        if(HOLOSCAN_BUILD_SHARED_LIBS)
            set(inference_npp_dependency "libnpp.so.13")
        else()
            set(inference_npp_dependency "libnpp.so.13-dev")
        endif()
        if(NOT package_dependencies MATCHES "(^|, )${inference_npp_dependency}(,|$)")
            message(FATAL_ERROR
                "${package_name} lacks the ${inference_npp_dependency} dependency: "
                "${package_dependencies}")
        endif()
        if(package_dependencies MATCHES "libnvrtc")
            message(FATAL_ERROR "${package_name} must not depend on NVRTC: ${package_dependencies}")
        endif()
    elseif(package_name STREQUAL "holoscan-visualization")
        string(FIND "${package_dependencies}"
            "holoscan-core (>= ${HOLOSCAN_PACKAGE_VERSION}~), holoscan-core (<< ${HOLOSCAN_PACKAGE_VERSION}.1~)" core_dependency_index)
        if(core_dependency_index EQUAL -1)
            message(FATAL_ERROR "${package_name} lacks its core release dependency: ${package_dependencies}")
        endif()
        if(NOT package_dependencies MATCHES "(^|, )libvulkan1(,|$)")
            message(FATAL_ERROR "${package_name} lacks the libvulkan1 dependency: ${package_dependencies}")
        endif()
        if(NOT package_recommendations STREQUAL "libdrm2, libegl1, libx11-6, libxrandr2")
            message(FATAL_ERROR
                "${package_name} has unexpected recommendations: ${package_recommendations}")
        endif()
    endif()
endforeach()

set(expected_meta_dependencies)
foreach(package_name IN ITEMS holoscan-core holoscan-vision holoscan-inference
    holoscan-visualization)
    if(expected_meta_dependencies)
        string(APPEND expected_meta_dependencies ", ")
    endif()
    string(APPEND expected_meta_dependencies "${package_name} (= ${HOLOSCAN_PACKAGE_VERSION})")
endforeach()

set(meta_input_modes version camera development)
if(HOLOSCAN_BUILD_VISION AND HOLOSCAN_BUILD_INFERENCE AND HOLOSCAN_BUILD_VISUALIZATION)
    list(APPEND meta_input_modes payloads release-payloads)
endif()

if(HOLOSCAN_BUILD_EXAMPLES)
    set(examples_dir "${HOLOSCAN_CPACK_WORK_DIR}/payloads-with-examples")
    execute_process(
        COMMAND "${HOLOSCAN_CPACK_COMMAND}"
            --config "${HOLOSCAN_CPACK_CONFIG}"
            -G DEB
            -D HOLOSCAN_CPACK_INCLUDE_EXAMPLES=ON
            -B "${examples_dir}"
        RESULT_VARIABLE cpack_result
        OUTPUT_VARIABLE cpack_output
        ERROR_VARIABLE cpack_error
    )
    if(NOT cpack_result EQUAL 0)
        message(FATAL_ERROR
            "Opt-in example CPack Debian generation failed with exit code ${cpack_result}:\n"
            "${cpack_output}\n${cpack_error}")
    endif()
    file(GLOB core_packages "${examples_dir}/holoscan-core*.deb")
    list(LENGTH core_packages core_package_count)
    if(NOT core_package_count EQUAL 1)
        message(FATAL_ERROR "Expected one opt-in example core package, found: ${core_packages}")
    endif()
    execute_process(
        COMMAND "${HOLOSCAN_DPKG_DEB_COMMAND}" --contents "${core_packages}"
        RESULT_VARIABLE contents_result
        OUTPUT_VARIABLE package_contents
        ERROR_VARIABLE contents_error
    )
    if(NOT contents_result EQUAL 0)
        message(FATAL_ERROR "Unable to inspect ${core_packages}: ${contents_error}")
    endif()
    set(examples_prefix "./usr/${HOLOSCAN_INSTALL_LIB_DIR}/holoscan/examples")
    require_package_path("${package_contents}" holoscan-core
        "${examples_prefix}/download_example_data")
    if(HOLOSCAN_BUILD_TESTING_LIBRARY)
        require_package_path("${package_contents}" holoscan-core
            "${examples_prefix}/operator_testing")
    endif()
    if(HOLOSCAN_READINESS_EXAMPLES_ENABLED)
        set(readiness_native_names fd_wait_modes condition_modes configured_capture callback_notifications)
        if(HOLOSCAN_RDMA_EXAMPLES_ENABLED)
            list(APPEND readiness_native_names rdma_admission)
        endif()
        set(relocated_examples "${HOLOSCAN_CPACK_WORK_DIR}/relocated-native-examples")
        foreach(group IN ITEMS core essential rdma-readiness)
            file(GLOB group_packages "${examples_dir}/holoscan-${group}*.deb")
            list(LENGTH group_packages group_count)
            if(NOT group_count EQUAL 1)
                message(FATAL_ERROR "Expected one ${group} example package: ${group_packages}")
            endif()
            list(GET group_packages 0 group_package)
            execute_process(COMMAND "${HOLOSCAN_DPKG_DEB_COMMAND}" --contents "${group_package}"
                RESULT_VARIABLE result OUTPUT_VARIABLE contents ERROR_VARIABLE error)
            if(NOT result EQUAL 0)
                message(FATAL_ERROR "Cannot inspect ${group_package}: ${error}")
            endif()
            if(contents MATCHES "/(site|dist)-packages/holoscan/")
                message(FATAL_ERROR "The native Debian package unexpectedly includes SDK Python")
            endif()
            check_python_provider_header_ownership("${contents}" "holoscan-${group}")
            foreach(example IN LISTS readiness_native_names)
                set(owner essential)
                if(example STREQUAL "rdma_admission")
                    set(owner rdma-readiness)
                endif()
                # Match the complete binary name, not the .cpp source owned by Core.
                if(contents MATCHES "/external_readiness/${example}(\n|$)")
                    if(NOT group STREQUAL owner)
                        message(FATAL_ERROR "${example} is incorrectly shipped by ${group}")
                    endif()
                elseif(group STREQUAL owner)
                    message(FATAL_ERROR "${owner} is missing shipped ${example}")
                endif()
            endforeach()
            foreach(source IN ITEMS CMakeLists.txt CMakeLists.min.txt readiness_examples.cmake
                    demo_native.cpp pipe_burst_test.cpp)
                if(group STREQUAL "core")
                    require_package_path("${contents}" "${group}"
                        "${examples_prefix}/external_readiness/${source}")
                else()
                    forbid_package_path("${contents}" "${group}"
                        "${examples_prefix}/external_readiness/${source}")
                endif()
            endforeach()
            if(group STREQUAL "core")
                require_package_path("${contents}" "${group}"
                    "${examples_prefix}/cmake/HoloscanExampleInstall.cmake")
            else()
                forbid_package_path("${contents}" "${group}"
                    "${examples_prefix}/cmake/HoloscanExampleInstall.cmake")
            endif()
            if(HOLOSCAN_BUILD_PYTHON AND group STREQUAL "essential")
                foreach(script IN ITEMS readiness_demo async_readiness configured_capture callback_notifications)
                    require_package_path("${contents}" "${group}"
                        "${examples_prefix}/external_readiness/${script}.py")
                endforeach()
                if(NOT contents MATCHES "/external_readiness/readiness_demo_native[^/\n]*\\.so(\n|$)")
                    message(FATAL_ERROR "Essential examples lack their matched native Python helper")
                endif()
            elseif(contents MATCHES "/external_readiness/readiness_demo_native[^/\n]*\\.so(\n|$)")
                message(FATAL_ERROR "Unexpected Python helper owner ${group}")
            endif()
            if(contents MATCHES "/external_readiness/pipe_burst_test(\n|$)"
                    OR contents MATCHES "/(holoscan_test_support|_callback_test_support|_bridge_test_support|_condition_bridge_mismatch_support)[^/\n]*\\.so")
                message(FATAL_ERROR "Private test binary shipped in ${group}")
            endif()
            execute_process(COMMAND "${HOLOSCAN_DPKG_DEB_COMMAND}" --extract
                "${group_package}" "${relocated_examples}"
                RESULT_VARIABLE result ERROR_VARIABLE error)
            if(NOT result EQUAL 0)
                message(FATAL_ERROR "Cannot relocate ${group_package}: ${error}")
            endif()
        endforeach()
        foreach(example IN LISTS readiness_native_names)
            set(executable
                "${relocated_examples}/usr/${HOLOSCAN_INSTALL_LIB_DIR}/holoscan/examples/external_readiness/${example}")
            execute_process(COMMAND "${CMAKE_COMMAND}" -E env
                --unset=LD_LIBRARY_PATH --unset=LD_PRELOAD --unset=DYLD_LIBRARY_PATH ldd "${executable}"
                RESULT_VARIABLE result OUTPUT_VARIABLE dependencies ERROR_VARIABLE error TIMEOUT 10)
            file(WRITE "${HOLOSCAN_CPACK_WORK_DIR}/deb-${example}-dependencies.log"
                "${dependencies}${error}")
            if(NOT result EQUAL 0)
                message(FATAL_ERROR "Cannot resolve Debian ${example} dependencies: ${error}")
            endif()
            string(REGEX MATCHALL "[^\n]*(libholoscan|libholomq|libiceoryx2)[^\n]*" sdk_dependencies
                "${dependencies}")
            file(REAL_PATH "${relocated_examples}/usr" canonical_prefix)
            set(required_adapter essential)
            if(example STREQUAL "condition_modes")
                set(required_adapter "")
            elseif(example STREQUAL "rdma_admission")
                set(required_adapter rdma_readiness)
            endif()
            set(found_core OFF)
            set(found_adapter OFF)
            foreach(dependency IN LISTS sdk_dependencies)
                if(NOT dependency MATCHES "=> ([^ \t]+)")
                    message(FATAL_ERROR "Unresolved Debian SDK dependency: ${dependency}")
                endif()
                file(REAL_PATH "${CMAKE_MATCH_1}" resolved_dependency)
                cmake_path(IS_PREFIX canonical_prefix "${resolved_dependency}" NORMALIZE inside_prefix)
                if(NOT inside_prefix OR NOT EXISTS "${resolved_dependency}")
                    message(FATAL_ERROR "Debian ${example} resolved an external SDK dependency: ${dependency} -> ${resolved_dependency}")
                endif()
                file(APPEND "${HOLOSCAN_CPACK_WORK_DIR}/deb-${example}-dependencies.log"
                    "resolved: ${resolved_dependency}\n")
                get_filename_component(dependency_name "${resolved_dependency}" NAME)
                if(dependency_name MATCHES "^libholoscan_core\\.")
                    set(found_core ON)
                elseif(dependency_name MATCHES "^libholoscan_${required_adapter}\\.")
                    set(found_adapter ON)
                endif()
            endforeach()
            if(HOLOSCAN_BUILD_SHARED_LIBS)
                if(NOT found_core)
                    message(FATAL_ERROR "Debian ${example} lacks its Core shared dependency row")
                endif()
                if(required_adapter AND NOT found_adapter)
                    message(FATAL_ERROR "Debian ${example} lacks its ${required_adapter} shared dependency row")
                endif()
            endif()
            execute_process(COMMAND "${CMAKE_COMMAND}" -E env
                --unset=LD_LIBRARY_PATH --unset=LD_PRELOAD --unset=DYLD_LIBRARY_PATH "${executable}"
                RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 30)
            file(WRITE "${HOLOSCAN_CPACK_WORK_DIR}/deb-${example}.log" "${output}${error}")
            if(NOT result EQUAL 0 OR NOT "${output}${error}" MATCHES "${example}:")
                message(FATAL_ERROR "Relocated Debian ${example} failed: ${output}${error}")
            endif()
        endforeach()
    endif()
endif()
set(meta_args)
set(release_meta_args)
foreach(payload_package IN LISTS payload_packages)
    list(APPEND meta_args --package "${payload_package}")
    get_debian_field("${payload_package}" Package payload_name)
    if(NOT payload_name MATCHES "^holoscan-(essential|rdma-readiness)$")
        list(APPEND release_meta_args --package "${payload_package}")
    endif()
endforeach()
foreach(input_mode IN LISTS meta_input_modes)
    set(meta_dir "${HOLOSCAN_CPACK_WORK_DIR}/meta-${input_mode}")
    set(expected_dependencies "${expected_meta_dependencies}")
    if(input_mode STREQUAL "payloads")
        set(input_args ${meta_args})
    elseif(input_mode STREQUAL "release-payloads")
        set(input_args ${release_meta_args})
    elseif(input_mode STREQUAL "development")
        set(input_args --version "${HOLOSCAN_PACKAGE_VERSION}"
            --feature essential --feature rdma-readiness)
        set(expected_dependencies "holoscan-core (= ${HOLOSCAN_PACKAGE_VERSION})")
        foreach(package_name IN ITEMS holoscan-essential holoscan-rdma-readiness
            holoscan-vision holoscan-inference holoscan-visualization)
            string(APPEND expected_dependencies ", ${package_name} (= ${HOLOSCAN_PACKAGE_VERSION})")
        endforeach()
    elseif(input_mode STREQUAL "camera")
        set(input_args --version "${HOLOSCAN_PACKAGE_VERSION}" --feature camera)
        string(APPEND expected_dependencies
            ", holoscan-camera (>= 1.1.0~), holoscan-camera (<< 1.2~)")
    else()
        set(input_args --version "${HOLOSCAN_PACKAGE_VERSION}")
    endif()
    execute_process(
        COMMAND "${HOLOSCAN_META_DEB_SCRIPT}" --output-dir "${meta_dir}" ${input_args}
        RESULT_VARIABLE meta_result ERROR_VARIABLE meta_error)
    if(NOT meta_result EQUAL 0)
        message(FATAL_ERROR "Meta-package generation (${input_mode}) failed: ${meta_error}")
    endif()
    file(GLOB meta_packages "${meta_dir}/holoscan_*_all.deb")
    list(LENGTH meta_packages meta_count)
    if(NOT meta_count EQUAL 1)
        message(FATAL_ERROR "Expected one ${input_mode} meta-package, found ${meta_count}")
    endif()
    list(GET meta_packages 0 meta_package)
    get_debian_field("${meta_package}" Package meta_name)
    get_debian_field("${meta_package}" Depends meta_dependencies)
    if(NOT meta_name STREQUAL "holoscan" OR
            NOT meta_dependencies STREQUAL expected_dependencies)
        message(FATAL_ERROR
            "Wrong ${input_mode} meta-package contract: ${meta_name}: ${meta_dependencies}")
    endif()
endforeach()
