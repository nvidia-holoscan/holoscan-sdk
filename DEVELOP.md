# Developer Resources

This document aims to guide users with recommended and advanced workflows to build and use Holoscan SDK. This is generally not the simplest way to use the SDK, so make sure to review the [project README](./README.md) before getting started.

> [!WARNING]
> **Disclaimer**: we only recommend building the SDK from source if you are a developer of the SDK, or need to build the SDK with debug symbols or other options not used as part of the published packages.
>
> - If you want to write your own operator or application, you can use the SDK as a dependency (and contribute to [HoloHub](https://github.com/nvidia-holoscan/holohub)).
> - If you need to make other modifications to the SDK, [file a feature or bug request](https://forums.developer.nvidia.com/c/robotics-edge-computing/holoscan/757).
> - Refer to the [Holoscan SDK User Guide installation instructions](https://docs.nvidia.com/holoscan/sdk-user-guide/sdk_installation.html#install-the-sdk) for guidance on installing Holoscan SDK from published packages.

## Table of Contents

- [Building the SDK from source](#building-the-sdk-from-source)
  - [Prerequisites](#prerequisites)
  - [(Recommended) using the `run` script](#recommended-using-the-run-script)
  - [Cross-compilation](#cross-compilation)
  - [(Advanced) Docker + CMake](#advanced-docker--cmake)
  - [(Advanced) Local environment + CMake](#advanced-local-environment--cmake)
  - [Build Variants and Configuration](#build-variants-and-configuration)
  - [Choosing an iceoryx2 dependency](#choosing-an-iceoryx2-dependency)
- [Building the development-container artifact](#building-the-development-container-artifact)
- [Utilities](#utilities)
  - [Testing](#testing)
    - [Test Types and Categories](#test-types-and-categories)
    - [Test Execution Methods](#test-execution-methods)
    - [Test Environment](#test-environment)
    - [Test Configuration](#test-configuration)
    - [Reproducing Test Failures](#reproducing-test-failures)
  - [Code Coverage](#code-coverage)
  - [Debugging](#debugging)
    - [Sanitizer Builds](#sanitizer-builds)
  - [Linting](#linting)
  - [Pre-commit hooks](#pre-commit-hooks)
  - [ABI, Visibility, and Header Guards](#abi-visibility-and-header-guards)
  - [Building the User Guide](#building-the-user-guide)

## Building the SDK from source

### Prerequisites

- Prerequisites for each supported platform are documented in [the user guide](https://docs.nvidia.com/holoscan/sdk-user-guide/sdk_installation.html#prerequisites).
- To build and run the SDK in a containerized environment (recommended) you'll need:
  - the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) v1.12.2+
  - [Docker](https://docs.docker.com/engine/install/ubuntu/#install-using-the-repository), including the buildx plugin (`docker-buildx-plugin`)

### (Recommended) Using the `run` script

Call **`./run build`** within the repository to build the build container and the CMake project.

- *If you encounter errors during the CMake build, you can execute `./run clear_cache` to remove cache/build/install folders*
- *Execute `./run build --help` for more information*
- *Execute `./run build --dryrun` to see the commands that will be executed*
- *That command can be broken-up in more granular commands also:*

  ```sh
  ./run check_system_deps  # ensure the system is properly configured for building
  ./run build_image        # create the build Docker container
  ./run build              # run the CMake configuration, build, and install steps
  ```

Call the **`./run launch`** command to start and enter the build container.

The commands in this guide run from the SDK source root. `launch` starts in
the default build directory, for example `build-x86_64`. To make directory
selection explicit:

```bash
BUILD_DIR=$(./run get_build_dir)
INSTALL_DIR=$(./run get_install_dir)

# Enter the build tree; equivalent to ./run launch.
./run launch "${BUILD_DIR}"

# Or enter the install tree.
./run launch "${INSTALL_DIR}"
```

These queries return directory names relative to the directory containing `run`.
They honor `HOLOSCAN_BUILD_ARCH` and an explicit `--arch` argument, which takes
precedence; otherwise the target defaults to the host architecture. Use the same
target selection for building, querying paths, and launching. For example, set
`export HOLOSCAN_BUILD_ARCH=aarch64` before the commands above to select ARM64.
Selecting a target does not make its binaries executable on another architecture.

The queries describe the standard directory layout. If you build with a custom
`--buildpath` or `--installprefix`, pass that path explicitly instead.

- *Execute `./run launch --help` for more information*
- *Execute `./run launch --dryrun` to see the commands that will be executed*
- *Execute `./run launch --run-cmd "..."` to execute a bash command directly in the container*

Run the [**examples**](./examples) inside the container. Each example builds with the SDK and can also be built against an installed SDK using its `CMakeLists.min.txt`.

### Cross-compilation

While the Dockerfile to build the SDK does not currently support true cross-compilation, you can compile the Holoscan SDK for the developer kits (arm64) from a x86_64 host using an emulation environment.

1. [Install qemu](https://github.com/multiarch/qemu-user-static)
2. Clear your build cache: `./run clear_cache`
3. Rebuild for `linux/arm64` using `--arch|-a` or `HOLOSCAN_BUILD_ARCH`:
    - `./run build --arch arm64`
    - `HOLOSCAN_BUILD_ARCH=arm64 ./run build`

You can then copy the `install` folder generated by CMake to a developer kit with a configured environment or within a container to use for running and developing applications.

### (Advanced) Docker + CMake

The [`run`](./run) script mentioned above is helpful to understand how Docker and CMake are configured and run, as commands will be printed when running it or using `--dryrun`.
We recommend looking at those commands if you want to use Docker and CMake manually, and reading the comments inside the script for details about each parameter (specifically the `build()` and `launch()` methods).

### (Advanced) Local environment + CMake

> [!WARNING]
> **Disclaimer**: this method of building the SDK is not actively tested or maintained. Instructions below might go out of date.

#### Software Requirements

To build the Holoscan SDK on a local environment, refer to the list of dependencies installed in the top-level [Dockerfile](./Dockerfile).

The core runtime also needs the NVML development header (`nvml.h`) at build time. The
SDK Dockerfile installs `cuda-nvml-dev`. For native Linux or Windows builds, install the
corresponding NVML development files and make the header available on the compiler's
include path. NVML is loaded optionally at runtime; the SDK does not link against it.
If the NVML library or query is unavailable, CUDA driver API detection remains available.

For CMake to find these dependencies, install them in default system paths, or pass `CMAKE_PREFIX_PATH`, `CMAKE_LIBRARY_PATH`, and/or `CMAKE_INCLUDE_PATH` during configuration.

#### Build example

```sh
# Configure
cmake -S $source_dir -B $build_dir \
  -G Ninja \
  -D CMAKE_BUILD_TYPE=Release \
  -D CUDAToolkit_ROOT:PATH="/usr/local/cuda"

# Build
cmake --build $build_dir -j

# Install
cmake --install $build_dir --prefix $install_dir
```

The commands to run the [**examples**](./examples) are then the same as in the dockerized environment.

#### Native Windows compiler caching

Use the Ninja generator (`-G Ninja`) with an already installed `sccache.exe` and
an MSVC toolchain. The CMake option `HOLOSCAN_USE_SCCACHE=ON` configures native C and
C++ compiler launchers without Bash. CMake's Visual Studio generators do not run
these compiler launchers.
Use `SCCACHE_BIN_PATH` to select an explicit executable if it is outside the current PATH.
The launcher uses the SDK cache directory by default; existing `SCCACHE_DIR` and
`SCCACHE_CACHE_SIZE` environment settings override the local defaults at configure time.
Explicit server/backend settings remain the caller's responsibility.

Debug and RelWithDebInfo builds default to embedded MSVC debug information (`/Z7`)
when no `CMAKE_MSVC_DEBUG_INFORMATION_FORMAT` was supplied. An explicit caller setting
is preserved. This native path does not configure CUDA or Rust caching. Setting
`HOLOSCAN_USE_SCCACHE=OFF` retains ordinary compiler invocation; Unix launcher behavior
is unchanged. Validate actual cache hits with the selected native toolchain before
relying on caching for a CI profile.

### Build Variants and Configuration

The SDK can be built with different configurations to match various deployment targets:

**CUDA Version**: 13 (pinned by the 5.x build image).

**Architectures**: x86_64, aarch64 (defaults to the host architecture)

```sh
./run build --arch aarch64
# or
export HOLOSCAN_BUILD_ARCH=aarch64
./run build
```

**Build Types**: Release (default), Debug, RelWithDebInfo

```sh
./run build --type debug
# or
export CMAKE_BUILD_TYPE=Debug
./run build
```

The current directory layout is `build-<arch>` and `install-<arch>`, for example
`build-x86_64` and `install-aarch64`. Use the queries above in commands that need
a path so that they follow any future naming changes.

### Choosing an iceoryx2 dependency

The default build fetches a full-SHA snapshot from the public
[nvidia-holoscan/iceoryx2 fork](https://github.com/nvidia-holoscan/iceoryx2).
To build against an installed package, select its prefix and require the package:

```bash
cmake -S . -B build \
  -DHOLOMQ_ICEORYX2_PREFIX=/path/to/patched/iceoryx2 \
  -DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON
```

The prefix must contain the C++, C, and building-blocks package configurations,
headers, and libraries from one complete installation. The package must contain
the HoloMQ changes required by this SDK and match its linkage and toolchain.
`HOLOMQ_ICEORYX2_PREFIX` can also be supplied through the configure environment.
CMake requests the exact `HOLOMQ_ICEORYX2_CXX_VERSION`, which defaults to `0.9.3`.

`CMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx` is CMake's per-package control for making
the lookup required. A missing or incompatible C++ package fails configuration
before the iceoryx2 source fallback is reached. Omit this setting to allow the
pinned source fallback when no compatible installed package is found. A selected
installation with mixed package origins, inconsistent versions, or missing
linkage targets fails configuration rather than combining it with another
provider. The global `CPM_USE_LOCAL_PACKAGES` setting can remain enabled for
other dependencies; iceoryx2 source fallback temporarily disables ambient
package lookup and restores the caller's settings afterward.

For a caller-owned source checkout, use CPM's source override:

```bash
cmake -S . -B build -DCPM_iceoryx2-cxx_SOURCE=/path/to/patched/iceoryx2
```

The checkout must declare the requested `HOLOMQ_ICEORYX2_CXX_VERSION`. When
reconfiguring an existing build for a source checkout, remove any explicit
`HOLOMQ_ICEORYX2_PREFIX` setting; a source-only request bypasses cached installed
package locations. If both an optional prefix and a source checkout are given,
the prefix is tried first. Use the required-package setting for installed
providers and leave it unset when selecting a source checkout; requesting both
required installed-package mode and an explicit source is an error.

The Docker wrapper accepts these definitions through
`./run build --config`; provider paths must be visible inside the build container.
Nested SDK tests receive the configured source or prefix, including a prefix
that was supplied only in the parent configure environment.

A version setting selects a provider; it does not adapt the SDK to a different
API or establish ABI/runtime compatibility. In particular, upstream `0.9.3`
without the carried HoloMQ changes is insufficient, and using `0.10` requires
the corresponding SDK adapter update.

## Building the development-container artifact

The public [`Dockerfile.dev`](./Dockerfile.dev) produces the released development
container: a CUDA 13 TensorRT/DLFW environment with the SDK installation,
C++ toolchain, Python support, examples, and runtime dependencies already installed.
The artifact has one supported public variant for amd64 and arm64; internal package
qualification must not introduce a second public container or change its `/usr` layout.

Build the artifact from the repository root. This builds and installs the SDK first, then
constructs the development-container image:

```sh
./run build_dev_image
```

If the matching `install-x86_64` (or `install-aarch64-dgpu`) SDK installation already
exists, skip the prerequisite build with:

```sh
./run build_dev_image --standalone
```

Use `./run launch_dev` to open the image locally, or `--run-cmd` for a non-interactive
command:

```sh
./run launch_dev --run-cmd 'python3 -c "import holoscan"'
```

The image includes a build, debug, and profile baseline. Inspect the available
tool inventory at any time with:

```sh
./run launch_dev --run-cmd 'holoscan-development-tools report'
```

The report is diagnostic: the container's blocking checks focus on C++ and
Python build capabilities and installed SDK consumers rather than making every
convenience-tool executable name a compatibility promise.

Editors and application-specific stacks such as ROS and GStreamer are not part
of this baseline; add them in a downstream image when needed.

For supported GPU and OS configurations on amd64 and arm64, see the
[tested platform matrix](./docs/sdk_installation.mdx#tested-platforms).
The `build_dev_image` and `launch_dev` commands currently require the CUDA 13
`dgpu` target (`GPU=dgpu`).
This artifact is for developing applications
against the SDK installed under `/usr`; use `build` for SDK source development.

## Utilities

Some utilities are available in the [`scripts`](./scripts) folder, others closer to the built process are listed below:

### Testing

Existing tests are using GTest for C++ and pytest for Python, and can be found under [tests](./tests/) and [python/tests](./python/tests/) respectively. The Holoscan SDK uses CTest as a framework to build and execute these tests.

#### Test Types and Categories

The SDK includes several types of tests:

1. **Core HSDK Tests**: Unit, integration, and system tests for the SDK core functionality
   - Located in `tests/` directory
   - C++ tests using GTest
   - Python tests using pytest

2. **Example Tests**: Validation that SDK examples build and run correctly
   - Tests examples from the installation tree
   - Ensures examples work with the installed SDK

#### Test Execution Methods

You can run tests using the `./run` script:

```sh
# Run all tests
./run test

# Run specific test by name (regex supported)
./run test --name <test_name>

# Run with verbose output
./run test --verbose

# Run with additional CTest options
./run test --options "-R <test_regex> --output-on-failure"
```

> [!TIP]
> Run `run test --help` to see additional options.

#### Test Environment

When using the `./run test` command, tests run inside containers, which ensures:

- Consistent environment regardless of host system
- Access to GPU via NVIDIA Container Toolkit
- Isolation from host system dependencies

The `./run` script manages the container environment automatically. For advanced scenarios, tests can also be run directly on the host system (outside containers), but this requires manual setup and configuration.

#### Test Configuration

Test configuration is controlled through:

- **Environment variables**:
  - `HOLOSCAN_INPUT_PATH`: Path to test data
  - `HOLOSCAN_TESTS_DATA_PATH`: Path to test-specific data
  - `PYTHONPATH`: Python module search path
- **Test data**: when a test needs data, point `HOLOSCAN_INPUT_PATH` / `HOLOSCAN_TESTS_DATA_PATH` at the dataset location. The 5.x skeleton tests do not require downloaded data.

#### Reproducing Test Failures

When a test fails (especially from CI), you can reproduce it locally:

1. **Identify the test**: From CI logs or CDash, note the exact test name

2. **Match the build configuration**:

   ```sh
   export HOLOSCAN_BUILD_ARCH=x86_64  # or aarch64, match CI
   export CMAKE_BUILD_TYPE=Release   # match the build being tested
   ```

3. **Run the specific test**:

   ```sh
   # Using run script
   ./run test --name <test_name> --verbose

   # Or with additional CTest options
   ./run test --options "-R <test_name> --verbose --output-on-failure"
   ```

4. **Debug in interactive container** (from build tree):

   ```sh
   ./run launch
   # Inside the container, already in the selected build directory:
   ctest -R <test_name> --verbose --output-on-failure
   ```

   Note: The container is automatically managed by the `./run` script.

5. **Run an example from the install tree**:

   ```sh
   # Launch a container with the install tree mounted
   INSTALL_DIR=$(./run get_install_dir)
   ./run launch "${INSTALL_DIR}"
   # Inside the container, configure an example against this install directory.
   # Each example ships a CMakeLists.min.txt that uses find_package(holoscan).
   cmake -S <example_src_dir> -B <example_build_dir> \
     -DCMAKE_PREFIX_PATH="${PWD}"
   cmake --build <example_build_dir> -j
   ctest --test-dir <example_build_dir> --output-on-failure
   ```

6. **Check test artifacts**: For visual tests (e.g., Holoviz), check for:
   - `*_fail.png`: Actual output that failed
   - `*_ref.png`: Expected reference image

### Code Coverage

The SDK supports host C/C++ coverage with GCC/gcov and gcovr 8.7 or newer on Linux.
Coverage is off by default. Use a dedicated single-configuration build, separate from
ordinary and sanitizer builds. The development image supplies gcovr and the
toolchain's gcov.

Rebuild an older cached development image to pick up gcovr 8.7 or newer. Version
8.7 fixes a [performance regression in detailed HTML generation](https://www.gcovr.com/en/stable/changelog.html)
for template-heavy files that affects gcovr 8.4–8.6.

From the SDK source root, configure and build:

```sh
./run build -d build-coverage --config \
  "-DHOLOSCAN_ENABLE_COVERAGE:BOOL=ON \
   -DHOLOSCAN_BUILD_TESTS:BOOL=ON -DBUILD_TESTING:BOOL=ON \
   -DHOLOSCAN_BUILD_PYTHON:BOOL=ON -DHOLOSCAN_BUILD_EXAMPLES:BOOL=ON \
   -DHOLOSCAN_BUILD_BENCHMARKS:BOOL=ON \
   -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++"
```

Rebuild whenever sources or build options change. Instrumentation adds `-Og`,
debug information, and atomic profile counters to C/C++ compilation; the build
type's other definitions remain in effect. Coverage builds are for measuring
execution, rather than comparing production performance.

Run a fresh measurement of all configured CTest entries inside the SDK
development container:

```sh
./run launch build-coverage --run-cmd \
  "python3 ../scripts/generate_coverage_report.py run -j 4"
```

The command validates that the build is coverage-enabled, checks the CTest
selection, removes old `.gcda` runtime counters, runs the selected tests, and
generates HTML and JSON reports. Compiler `.gcno` notes and binaries are retained.
An empty selection fails before counters are reset. The script does not build
missing test targets: build the SDK or the selected targets first.

Keep Python, examples, and benchmarks enabled when measuring the normal SDK
test configuration. Their CTest cases also exercise SDK C++ code, including
binding and authoring paths that a native-only selection can leave uncovered.
For a quick check or targeted investigation, use a focused selection such as
`run -R '^TIME\.'`; its overall percentage is not a full-suite baseline.

An unfiltered measurement uses every configured CTest entry. Use `-R`/`-E` to
include/exclude test names, `-L` for a label, `-j` for test/report parallelism, and
`--timeout` to set CTest's default per-test timeout. For a non-default compiler
version, select its matching gcov with `--gcov /path/to/gcov`; incompatible
compiler/counter formats fail report generation.

`--tests-from-file /path/to/test-names.txt` selects an explicit list of CTest
names (one per line) with CTest 3.29 or newer. The report's scope banner identifies
filtered measurements, the test selection, failures/skips, and whether Python,
examples, and optional modules were enabled. A small focused run can have very
low overall coverage because compiled production code outside the selection is
still in the denominator. It is not a measurement of the full test suite.

Open `build-coverage/coverage-html/index.html` on the host. It points to the latest
attempt's report. Each attempt has a separate timestamped directory with:

- A browsable directory summary and annotated source pages with line/branch data.
- `coverage.json`, containing the gcovr measurements.
- `summary.json`, containing merged per-file and overall coverage totals.
- `run.json`, recording the source revision when available, build configuration,
  tool versions, selected tests, failures, skips, and report status.
- `ctest.log` and `ctest.xml` for a fresh run, and `gcovr.log` for report generation.

Keep the entire attempt directory when sharing an HTML report, including its
stylesheets, scripts, and source pages. Earlier snapshots remain available.
`--output-dir` selects a different report collection directory; an existing
nonempty directory must already belong to this reporting workflow.

Report accumulated counters without resetting or running tests, or reset them
explicitly for a custom measurement:

```sh
./run launch build-coverage --run-cmd \
  "python3 ../scripts/generate_coverage_report.py report"
./run launch build-coverage --run-cmd \
  "python3 ../scripts/generate_coverage_report.py reset"
```

Accumulated reports mark their test selection as unknown. Do not run other
instrumented programs in the same build during a fresh measurement; they also
contribute counters. The workflow locks its own run/report/reset operations
against one another. Use `--help` on the script or a subcommand for options.

Interpret the results within their measured scope:

- Production source filters include SDK Core/HoloMQ, headers, examples, and
  module source/binding trees. Tests, fetched dependencies, and generated build
  files stay outside production totals. Fixture-owned temporary installed-consumer
  builds marked `.holoscan-coverage-exclude` are also excluded.
- Files contribute only when the build emits coverage notes for them. Disabled
  modules and uncompiled sources are unmeasured, rather than measured at zero.
  Header/template coverage depends on the compiled instantiations. Local HTML
  reports merge records for the same source line across function/template
  instantiations, so a line is covered if any compiled instantiation executes it.
  Branches and calls from those instantiations are merged accordingly; function
  coverage still distinguishes instantiations. The detailed `coverage.json`
  retains the original per-instantiation records for further analysis.
- C++ binding sources under `python/holoscan/` and the headers they instantiate
  are instrumented. Python tests, examples, and benchmarks contribute C++
  coverage when they execute those bindings. Pure Python `.py` execution needs
  a separate Python coverage tool.
- CUDA-language sources, device kernels, and Rust dependencies are outside this
  instrumentation. Skipped or failed tests can leave only partial execution data.
- A failed CTest run still attempts to produce a report marked **PARTIAL** and
  preserves the failing command result. Skips are recorded; an all-skipped
  selection fails. Report-generation errors fail the command and produce an
  error page instead of silently reusing an older successful report.
- Branch data excludes compiler-identified unreachable branches and exception
  throw branches. Branch percentages can still reflect compiler-generated paths.
  Coverage records execution, not assertions or correctness; high coverage and
  passing tests do not prove that behavior is correct.

### Debugging

- **Debug symbols**: build with `./run build --type debug` (or
  `export CMAKE_BUILD_TYPE=Debug`); see
  [Build Variants and Configuration](#build-variants-and-configuration).
- **Verbose logs**: set `HOLOSCAN_LOG_LEVEL=TRACE` (or `DEBUG`) at runtime. The
  environment variable overrides any level set in code; see
  [Logging](./docs/holoscan_logging.mdx).
- **Sanitizers**: use AddressSanitizer or ThreadSanitizer in a separate build
  directory; see [Sanitizer Builds](#sanitizer-builds) for commands and limitations.
- **IDE and tooling**: CMake writes `compile_commands.json` to the build
  directory (`./run get_build_dir`); point clangd or other tools at it.

#### Sanitizer Builds

Build each sanitizer configuration in its own build directory. AddressSanitizer and
ThreadSanitizer instrument the same accesses and cannot be combined.

**AddressSanitizer** (`HOLOSCAN_ENABLE_GOOGLE_SANITIZER`):

```sh
./run build -d build-asan --config "-DHOLOSCAN_ENABLE_GOOGLE_SANITIZER:BOOL=ON"
./run launch build-asan --run-cmd \
  "ASAN_OPTIONS=symbolize=1:protect_shadow_gap=0 ctest --output-on-failure -R <test_regex>"
```

`protect_shadow_gap=0` keeps CUDA tests from failing with spurious out-of-memory errors.
LeakSanitizer checks every process at exit. Add `log_path=<dir>/report` to `ASAN_OPTIONS` to keep
one report file per process.

Python: preload the runtime, followed by `libstdc++`, into the tests that start the interpreter, and
turn leak checking off there because CPython keeps allocations alive at exit. The interpreter does
not link `libstdc++`; with the runtime alone, the first C++ exception raised in an extension module
aborts with `CHECK failed: ... real___cxa_throw`.

```sh
./run launch build-asan --run-cmd \
  'ASAN_OPTIONS=symbolize=1:protect_shadow_gap=0:detect_leaks=0 LD_PRELOAD="$(g++ -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)" ctest --output-on-failure -R "python|PYTHON|CUPY" -E python_absent'
```

Known limitations under AddressSanitizer:

- **Third-party leaks.** The Holoviz tests report leaks inside the NVIDIA GL driver, X11 `xcb`, and
  the Vulkan validation layer. Suppress them with a file containing `leak:libnvidia-glcore.so`,
  `leak:libGLX_nvidia.so`, `leak:libxcb.so`, and `leak:libVkLayer_khronos_validation.so` lines,
  passed as `LSAN_OPTIONS=suppressions=<file>`.
- **Deliberate leaks.** Quarantine tests, most named `*Quarantine*`, leak resources that pending
  device work may still use instead of freeing them.
- **CUDA-held references.** LeakSanitizer cannot scan CUDA driver memory, so an object whose last
  reference waits in a queued host function at exit is reported as leaked.
- **Installed-package consumers.** As under ThreadSanitizer, the `*installed*` tests build without
  the sanitizer flags. Their programs abort with "ASan runtime does not come first in initial
  library list".
- **Preloaded shims.** `BENCHMARK_CONTROL_LOOP_SPLIT_RCB_YIELD_SHIM` preloads its own shim ahead of
  the runtime and fails the same check. It passes with `verify_asan_link_order=0` in
  `ASAN_OPTIONS`.

**ThreadSanitizer** (`HOLOSCAN_ENABLE_THREAD_SANITIZER`):

On kernels that randomize 32 bits of the mmap base (`vm.mmap_rnd_bits=32`, the default on
Ubuntu 24.04), the GCC 13 ThreadSanitizer runtime aborts every instrumented process with
`FATAL: ThreadSanitizer: unexpected memory mapping`. The instrumented `flatc` generator runs during
the build, so the first build stops there too. Run the build and the tests under
`setarch "$(uname -m)" -R`, which disables address-space randomization for that process tree. The
container's default seccomp profile rejects that personality change, so pass
`--security-opt seccomp=unconfined`; `./run launch` forwards arguments it does not recognize to
`docker run`:

```sh
# Configure. Typing-stub generation imports the Python modules during the build, so turn it off
# (see "Python" below). On an affected kernel the build step stops when flatc aborts.
./run build -d build-tsan --config \
  "-DHOLOSCAN_ENABLE_THREAD_SANITIZER:BOOL=ON -DHOLOSCAN_BUILD_PYTHON_STUBS:BOOL=OFF"

# Build with address-space randomization disabled.
./run launch build-tsan --security-opt seccomp=unconfined \
  --run-cmd 'setarch "$(uname -m)" -R cmake --build . -j 8'

# Run tests the same way. TSAN_OPTIONS=log_path=<dir>/report keeps one report file per process.
./run launch build-tsan --security-opt seccomp=unconfined \
  --run-cmd 'TSAN_OPTIONS=halt_on_error=1 setarch "$(uname -m)" -R ctest --output-on-failure -R <test_regex>'
```

Alternatively, lower the host's randomization until the next reboot with
`sudo sysctl vm.mmap_rnd_bits=28`; `setarch` and the seccomp option are then unnecessary.

For a full-suite pass, use `TSAN_OPTIONS="halt_on_error=0 log_path=<dir>/report"`. Each process
keeps running after a report, writes its reports to its own file, and exits with code 66 if it
reported anything. Do not set `exitcode=0` to separate races from functional failures: the
sanitizer also intercepts crashes, and those tests would then pass.

Python: the interpreter is not instrumented, so importing an instrumented module fails with
`libtsan.so.2: cannot allocate memory in static TLS block`. Preload the runtime into the tests that
start the interpreter: the `python-*` entries, the `EXAMPLE_PYTHON_*` examples, and the `*CUPY*`
benchmarks. Do not preload it into `BENCHMARK_RUNTIME_AGGREGATE.python_absent_configuration`: it
configures a build without Python, and the preloaded compiler fails its checks. Set `LD_PRELOAD`
inside `setarch`, not before it: a process that loads the runtime while randomization is still on
aborts, and `setarch` itself would be the first. nanobind strips the extension modules in Release
builds; build with `--type rel-debug` to symbolize their frames.

```sh
./run launch build-tsan --security-opt seccomp=unconfined --run-cmd \
  'setarch "$(uname -m)" -R env LD_PRELOAD="$(g++ -print-file-name=libtsan.so)" ctest --output-on-failure -R "python|PYTHON|CUPY" -E python_absent'
```

Known limitations under ThreadSanitizer:

- **Managed shutdown signals.** Admission requires a single-threaded process. The sanitizer starts
  a background thread with the process's first thread and keeps it, so the managed-signal tests
  fail with `RUNTIME_MANAGED_SIGNAL_DOMAIN_REQUIRED` or a failed single-thread wait.
- **Holoviz.** The Holoviz tests and examples crash in the Vulkan driver's threads after device
  creation.
- **Installed-package consumers.** The `*installed*` tests build separate CMake projects without
  the sanitizer flags. Their programs load the instrumented libraries without the runtime first and
  crash on startup.
- **Uninstrumented synchronization.** The sanitizer cannot see synchronization performed only in
  uninstrumented code, such as CUDA stream order and host functions, or the iceoryx2 transport
  library. Review a report whose ordering depends on such code before treating it as a defect.
  Reports raised inside the iceoryx2 library can be suppressed with a file containing
  `called_from_lib:libiceoryx2_ffi_c.so`, passed as `TSAN_OPTIONS=suppressions=<file>`.
- **Timing.** Tests run roughly 5–15× slower, so timing assertions with tight bounds may fail
  without indicating a race.

To skip the first three groups, add
`-E "ManagedSignals|SignalAdmission|ManagedAsyncAdmission|RUNNING_AND_STOPPING|holoviz|HOLOVIZ|installed"`
to `ctest`.

### Linting

Linting is implemented with **[pre-commit](https://pre-commit.com)**. Hooks (Ruff, cpplint, cmakelint, codespell, copyright, clang-format, markdownlint, and standard file checks) are listed in `.pre-commit-config.yaml` at the **git repository root**; pre-commit downloads and caches each hook’s tools the first time they run.

From the build container (or any environment where you run `./run`), use:

```sh
./run lint                # runs pre-commit run --all-files from the repository root
./run lint --files <paths> # runs the hooks on the given files only
./run lint --from-ref <base> --to-ref HEAD  # runs the hooks on files changed since <base>
```

`./run lint` automatically resolves `pre-commit`: it prefers [`uvx`](https://docs.astral.sh/uv/guides/tools/) when available (runs in an isolated environment without polluting your Python install), falls back to an existing `pre-commit` on PATH, or pip-installs it as a last resort. It then resolves the git top-level, checks for `.pre-commit-config.yaml` there, and runs all hooks on every tracked file. That matches a full CI-style pass. Arguments, when given, are passed to `pre-commit run` instead of `--all-files`. For faster, commit-oriented runs on staged files only, install hooks with `pre-commit install` and use plain `git commit`, or run `pre-commit run` from the repository root (see [Pre-commit hooks](#pre-commit-hooks)).

> [!TIP]
> For hook-specific options and filtering, see `pre-commit run --help` and [.pre-commit-config.yaml](./.pre-commit-config.yaml).

### Pre-commit hooks

Contributors should enable **[pre-commit](https://pre-commit.com)** so checks run automatically on `git commit`. Use the **git repository root** (the directory that contains [`.pre-commit-config.yaml`](./.pre-commit-config.yaml)).

**Setup** (on the host or in a shell where you commit — not only inside Docker):

```sh
# Option A: using uvx (recommended -- isolated, no pip pollution)
# Install uv first if needed: https://docs.astral.sh/uv/getting-started/installation/
uvx pre-commit install

# Option B: using pip
python3 -m pip install pre-commit
pre-commit install
```

**Run manually** (same as `./run lint` for a full-tree run):

```sh
# Option A: using uvx
uvx pre-commit run --all-files

# Option B: using pip-installed pre-commit
pre-commit run --all-files
```

Run a single hook by id (see the config file), for example:

```sh
pre-commit run ruff-check --all-files
pre-commit run clang-format --all-files
```

**What the hooks cover:**

| Area | Hooks / notes |
|------|----------------|
| Repository hygiene | `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-json`, `check-added-large-files` (standard [pre-commit-hooks](https://github.com/pre-commit/pre-commit-hooks)) |
| NVIDIA SPDX headers | `check-copyright` — runs [`scripts/check_copyright.py`](./scripts/check_copyright.py) |
| Whitespace | `remove-tabs` — tabs replaced with spaces in C++, CMake, Dockerfile, Markdown, Python, and shell sources (third-party trees excluded in config) |
| Python | `ruff-check` (with `--fix`) and `ruff-format` — rules in [`.ruff.toml`](./.ruff.toml) |
| Spelling | `codespell` — may rewrite files (`--write-changes`); settings in [`.codespell.toml`](./.codespell.toml) (`[tool.codespell]`); lines can be ignored with `// codespell-ignore` or `# codespell-ignore` |
| C/C++/CUDA style | `cpplint` and `clang-format` (clang-format version pinned in the mirror repo; binary must be available for that hook) |
| SDK and dependency includes | `check-include-style` requires angle brackets for `holoscan/`, `holomq/`, `fmt/`, and `iox2/` headers |
| CMake | `cmakelint` |
| Markdown | `markdownlint` — paths and config file are set in `.pre-commit-config.yaml` (alongside `.markdownlint.yaml` in this tree) |

**`check-include-style`:** Use angle brackets for headers rooted at `holoscan/`,
`holomq/`, `fmt/`, and `iox2/`, such as `#include <holoscan/holoscan.hpp>`
and `#include <iox2/node.hpp>`. These are SDK or dependency include paths;
angle brackets avoid lookup through private source directories.
The checker enforces these established roots explicitly. Quoted local and relative
private headers remain valid; other prefixes are outside this rule.
It checks literal includes in all conditional branches, ignores comments and string
literals, and excludes generated and vendor files. Macro-expanded header names are
outside its scope. clang-format sorts includes but does not change their delimiters.
Run `python3 scripts/check_include_style.py` from this tree to scan maintained sources,
or pass specific source paths. The same hook runs in local lint and CI.

**`check-copyright`:** Implemented by [`scripts/check_copyright.py`](./scripts/check_copyright.py). On `git commit`, pre-commit passes only **staged** paths. For `pre-commit run --all-files`, the script receives a wide file list and intersects it with changes since a default baseline (`origin/main` / `main` or `origin/release/latest` / `release/latest`, chosen from your current branch). Set **`HOLOSCAN_COPYRIGHT_BASE_REF`** or pass **`--intersect-since-ref REF`** to that script to pin the baseline. Run `python3 scripts/check_copyright.py --help` for all options.

**Relationship to `./run lint`:** They run the **same** hooks from the same config. `./run lint` always executes `pre-commit run --all-files` at the git root (entire tree). After `pre-commit install`, `git commit` runs hooks on **staged** files only. Several hooks apply auto-fixes (for example Ruff and codespell); review `git diff` after a full-tree run.

### ABI, Visibility, and Header Guards

Holoscan Core and SDK-owned C++ libraries follow the policy in this section.
Hand-written headers use
`#pragma once`, shared-library targets use hidden default visibility, and public
DSO ABI declarations use CMake-generated export headers such as
`<holoscan/holoscan_core_export.h>`.

HoloMQ is an SDK-owned library with a dedicated contributor policy:
[`docs/holomq/abi_and_exports.md`](./docs/holomq/abi_and_exports.md).
Use that document when changing HoloMQ public headers or ABI.

Fast checks run through `./run lint`. The staged semantic checks use CMake's
`compile_commands.json`:

```sh
cmake --build <build-dir> --target check-export-macro-semantics
cmake --build <build-dir> --target holomq-check-export-macro-semantics
cmake --build <build-dir> --target holomq-check-symbols
```

#### Exporting concrete Operator identity

An Operator used through typed Graph handles across shared-library boundaries
must opt in to provider-owned concrete identity. Declare this public static
member on the exact concrete class, using the class's existing CMake-generated
export annotation:

```cpp
[[nodiscard]] static const void* graph_operator_type_token(std::type_identity<MyOp>) noexcept;
```

Define it out of line in the owning library, including the public class header:

```cpp
const void* MyOp::graph_operator_type_token(std::type_identity<MyOp>) noexcept {
  static constinit std::byte token{};
  return &token;
}
```

Include `<type_traits>` for the declaration and `<cstddef>` for the definition.
Keep the sentinel mutable to prevent read-only identical-data folding from
merging different concrete identities. Its value is never read or written.
Return the same non-null address for the provider's lifetime, use a distinct
sentinel for each concrete type, and keep the provider loaded while its Graph
objects and handles exist. The accessor performs no allocation or registration.

Graph creation, lookup, typed proxy resolution, erased authoring references,
and lifecycle callback owner checks use this identity. The exact
`std::type_identity<MyOp>` argument prevents a derived class from reusing an
inherited base accessor; each exported concrete subclass needs its own opt-in.
This identity remains process-local cold authoring state and never enters
snapshots, execution plans, catalogs, traces, or wire records. Parameter and
payload tokens retain their separate existing identity contracts.

Rebuild the provider and all consumers together after adopting this contract;
the added out-of-line symbol requires the matching provider binary. Local
header-only Operators keep the existing local token. This mechanism does not
automatically repair third-party DLL Operators that have not opted in, and it
does not turn different concrete types with the same Params into one type.
`HolovizOp` provides the SDK-owned example of this pattern.

### Building the User Guide

The source of the user guide hosted at <https://docs.nvidia.com/holoscan/sdk-user-guide> is located in [docs](./docs/). From the **holoscan-sdk repository root**, use the repository wrapper to build or preview with Fern:

```bash
./run build_docs
./run live_docs
```

By default, these commands reuse a prepared local API tree or omit the
API-reference section when no tree exists, regardless of Fern credentials. Pass
`--with-library-mdx` explicitly to generate the API reference locally through
Docker without Fern login, or `--skip-library-mdx` to reuse the local tree even
when both flags are present. Other explicit options are forwarded unchanged.

See [docs/README.md](./docs/README.md) for authoring and publishing details.
