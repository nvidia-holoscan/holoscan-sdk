# Holoscan SDK

The **Holoscan SDK 5** provides C++ and Python APIs for multi-rate sensor-processing
pipelines. Applications compose operators through typed ports, declare timing
requirements, and compile the graph into an inspectable execution plan before
running it. Core modules provide inference, vision, and visualization operators.

The SDK is part of [NVIDIA Holoscan](https://developer.nvidia.com/holoscan-sdk),
alongside GPU platforms, sensor connectivity, HoloHub, and developer tools.
See the [SDK overview](./docs/overview.mdx) for the architecture and current scope.

## Table of Contents

- [Getting Started](#getting-started)
- [Obtaining the Holoscan SDK](#obtaining-the-holoscan-sdk)
- [Roadmap](#roadmap)
- [AI Coding Assistants](#ai-coding-assistants)
- [Troubleshooting and Feedback](#troubleshooting-and-feedback)
- [Contributing to Holoscan SDK](#contributing-to-holoscan-sdk)
- [Repository structure](#repository-structure)
- [License](#license)

## Getting Started

Check the [supported hardware and prerequisites](./docs/sdk_installation.mdx#prerequisites)
for this SDK version before selecting an installation method.

Start with a prebuilt [NGC container](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#ngc-container),
[Debian package](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#debian-package),
or [Python wheel](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#python-wheel),
then run a sample application from the user guide. Select the documentation version that
matches your installed SDK. For this 5.x development branch, follow the checked-in
[Getting Started guide](./docs/getting_started.mdx).

Building from source is documented in [DEVELOP.md](./DEVELOP.md). Running the SDK
test suite with `./run test` requires GPU access through the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

Use the guide for these next steps:

- [Compose, compile, and run a first graph](./docs/getting_started.mdx) in C++ or Python.
- [Choose domain modules](./docs/holoscan_modules.mdx) for inference, vision, and visualization.
- [Move an existing application from 5.0 to 5.1](./docs/migrating_from_50.mdx).
- Review [API compatibility boundaries](./docs/api_stability.mdx) and the
  [channel](./docs/benchmarks_channel.mdx) and [runtime](./docs/benchmarks_core_runtime.mdx)
  measurements, including their hardware, build, and workload caveats.

We also recommend visiting [NVIDIA HoloHub](https://github.com/nvidia-holoscan/holohub) to view
community projects and reusable components available for your Holoscan project.

## Obtaining the Holoscan SDK

The Holoscan User Guide documents several options to install and run the Holoscan SDK:

- As an [NGC Container 🐋](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#ngc-container)
- As a [Debian Package 📦️](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#debian-package)
- As a [Python Wheel 🐍](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#python-wheel)

Visit the [Holoscan User Guide](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#not-sure-what-to-choose) for
guidance to help choose which installation option may be right for your use case.

If the options above do not support your use case, you may prefer to [build the SDK from source](./DEVELOP.md).

Please review [Holoscan SDK prerequisites](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation#prerequisites)
before getting started.

## Roadmap

See [ROADMAP.md](./ROADMAP.md) for how monthly releases are planned, what the
5.x series is aiming at, and where to follow live milestones.
Release planning is tracked with [GitHub Milestones](https://github.com/nvidia-holoscan/holoscan-sdk/milestones).
Issues labeled `needs triage` sit outside a milestone and are revisited each month.
See the [GitHub Releases](https://github.com/nvidia-holoscan/holoscan-sdk/releases) page for what shipped in recent versions.

## AI Coding Assistants

The Holoscan SDK user guide includes
[AI Coding Assistants](./docs/ai_coding_agents.mdx)
guidance for grounding AI coding assistants in the 5.x API, examples, and
plan-admission diagnostics.

For this checkout, use the local guide and its `docs/fern/index.yml` page map.
For a published SDK, the hosted [machine-readable documentation index](https://docs.nvidia.com/holoscan/sdk-user-guide/llms.txt)
lists documentation versions. Use the matching version's index to find Markdown
pages; use matching source when the development version is not listed.

Holoscan also publishes coding-assistant skills in [`skills/`](./skills/README.md).
Install them from the NVIDIA catalog with the `skills` CLI:

```bash
npx skills add nvidia/skills
```

Check each skill's supported SDK versions before using it with this development
branch. See [skills/README.md](./skills/README.md) for install options, supported
workflows, and contribution limits.

## Troubleshooting and Feedback

We appreciate community discussion and feedback in support of Holoscan platform users and developers. We ask that users:

- Review the [Holoscan SDK Frequently Asked Questions](docs/hsdk_faq.mdx) document for common solutions and workarounds.
- Direct questions to the [NVIDIA Support Forum](https://forums.developer.nvidia.com/c/robotics-edge-computing/holoscan/757).
- Enter SDK issues on the [SDK GitHub Issues board](https://github.com/nvidia-holoscan/holoscan-sdk/issues).

## Contributing to Holoscan SDK

Holoscan SDK is developed internally and released as open source software. We welcome community contributions
and may include them in Holoscan SDK releases at our discretion. Please refer to the Holoscan SDK
[Contributing Guide](./CONTRIBUTING.md) for more information.

## Repository structure

The repository is organized as such:

- `benchmark/`: SDK performance coverage
- `ci/`: ABI export-macro allowlists and related CI artifacts
- `cmake/`: CMake configuration files
- `data/`: created during the build when dataset download is enabled
- `docs/`: user-guide MDX sources and images
- `examples/`: source code for the examples
- `include/`: source code for the holoscan SDK core
- `modules/`: source code for optional SDK modules, including Inference, Vision, and Visualization
- `python/`: python bindings for the holoscan SDK
- `schemas/`: FlatBuffers schema definitions
- `scripts/`: utility scripts
- `skills/`: agent-readable skills for installing and using the SDK from an AI coding assistant
- `src/`: source code for the holoscan SDK core
- `tests/`: tests for the holoscan SDK

## License

Holoscan SDK is licensed under the [Apache License, Version 2.0](./LICENSE.txt).
Third-party notices are listed in [NOTICE.txt](./NOTICE.txt).
