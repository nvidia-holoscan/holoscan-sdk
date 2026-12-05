# Security Policy: Holoscan SDK

## Reporting a Vulnerability

If you discover a potential security vulnerability in the Holoscan SDK, please **do not open a public issue** or discuss it in public forums.

Report it through one of the following channels:

- **NVIDIA Vulnerability Disclosure Program** (preferred): [NVIDIA Product Security](https://www.nvidia.com/en-us/security/)
- **Email:** [psirt@nvidia.com](mailto:psirt@nvidia.com)
  We encourage you to encrypt sensitive details using the [NVIDIA public PGP key](https://www.nvidia.com/en-us/security/pgp-key).
- **GitHub:** On [nvidia-holoscan/holoscan-sdk](https://github.com/nvidia-holoscan/holoscan-sdk), use **Security** → **Report a vulnerability** to submit a private advisory.

Please include:

- Product name (**Holoscan SDK**), version or branch (see `VERSION` at the repository root when reporting from source), and how it was obtained (e.g., Debian package, PyPI wheel, NGC container, or built from source).
- Type of vulnerability (e.g., memory corruption, insecure defaults, logic flaw).
- Step-by-step reproduction instructions.
- Proof-of-concept code or minimal reproducer, if available.
- Impact assessment (confidentiality, integrity, availability, scope).

Detailed reports help NVIDIA PSIRT validate severity, develop fixes, and publish security bulletins when appropriate. PSIRT will acknowledge receipt and work with engineering on remediation.

## Security Architecture & Context

The **Holoscan SDK** is a C++/Python software development kit for building low-latency streaming and AI sensor processing applications. It orchestrates operators in graphs, uses the GPU (CUDA) for compute, and ships modules for visualization (Vulkan-backed Holoviz), inference (Holoinfer on TensorRT), same-host inter-process communication (HoloMQ, built on iceoryx2, POSIX shared memory, and Unix domain sockets), and an experimental loopback WebTuner for runtime parameter modification.

**Classification:** Library / SDK. The SDK exposes no remote network service of its own; its only listeners are local (HoloMQ's Unix-domain fd-pass socket and, when an application starts it, the WebTuner's loopback TCP socket).

**Primary security responsibilities:**

- **Safe composition of native code:** Correctness and robustness of the core runtime, executors, and bindings so that application-defined graphs and parameters do not lead to exploitable memory corruption or undefined behavior beyond what the underlying platform already exposes.
- **Controlled use of privileged resources:** Appropriate use of CUDA, GPU memory, filesystem, and OS APIs when executing user-supplied operator code and configuration.
- **Local IPC and control surfaces:** Behavior of HoloMQ transports that exchange application data between processes on the same host, and of the experimental WebTuner, a development tool whose loopback HTTP/WebSocket endpoint is intended for a trusted network.

**Key boundaries and interfaces:**

- **Application configuration:** YAML-based application and operator configuration loaded from files or strings through yaml-cpp (`src/config/io.cpp` and related `src/config/` code), plus module-specific YAML such as Holoinfer's inference configuration.
- **User code and extensions:** Application operators and Python code run in the same trust domain as the host process unless the deployer isolates them (containers, separate users, etc.).
- **Inference:** Holoinfer (`modules/inference/`) loads models from caller-supplied paths through TensorRT (`modules/inference/src/infer/trt/`). ONNX models are converted to a serialized TensorRT engine written next to the model, and serialized engine files are deserialized directly when `is_engine_path` is set.
- **Same-host IPC (HoloMQ):** HoloMQ (`src/holomq/`, `cmake/HoloMQ.cmake`) carries messages and tensors between processes on the same host using iceoryx2, POSIX shared memory (`0600` segments), and an `AF_UNIX` fd-pass socket (`src/holomq/fd_pass/`) that enforces a same-UID `SO_PEERCRED` check before distributing CUDA VMM file descriptors.
- **Experimental WebTuner (development tool):** The `holoscan_experimental_params_web_tuner` library (`src/params/web_tuner.cpp`, `include/holoscan/experimental/params/web_tuner.hpp`) is compiled by default (`HOLOSCAN_BUILD_EXPERIMENTAL_PARAMS_WEB_TUNER=ON`). It is a development tool for tuning operator parameters while an application is running, intended for a trusted network shared with the person operating that application. It opens a listening socket only when an application calls `WebTuner::start()` or `run_with_tuner()`; it binds one loopback address (`127.0.0.1` or `::1`) and serves HTTP/WebSocket routes under `/__holoscan/tuner/v1/<scope_id>/`. See Accepted Risks.
- **Build and packaging:** CMake, CPack, containers, and scripts may fetch dependencies (`cmake/deps/`, with local patches under `cmake/deps/patches/`) and download datasets (`HOLOSCAN_DOWNLOAD_DATASETS`, default `ON`, via `cmake/modules/HoloscanDownloadData.cmake`).

### Threat Model

The following scenarios reflect the main security concerns for this codebase, including optional and auxiliary paths:

1. **Confidentiality and integrity of same-host IPC traffic (HoloMQ):** HoloMQ exchanges application payloads between processes on the same host over iceoryx2, POSIX shared memory, and Unix domain sockets; it has no network transport and no encryption, so its protection rests on OS identity and IPC-namespace isolation. The actual access boundary on its POSIX shared-memory segments (ref-count and host payload) is OS-enforced: they are created with mode `0600`, so the kernel refuses `shm_open` from a different-UID process outright. The fd-pass control socket separately enforces a same-UID check (`SO_PEERCRED`) before distributing any CUDA VMM file descriptor. Wire-visible ids (pool cookies: 64-bit; shm ref-count and shm pool ids: 32-bit) are CSPRNG-derived, but that is a second, narrower property layered on top of the `0600` boundary — it guards against a same-UID-but-uninvited local process enumerating or squatting a segment name, not against a different-UID attacker, who is already blocked by the permission bits. The shared-memory ref-count segment is intentionally mapped read-write into subscriber processes (see the HoloMQ cooperative-process assumption below); a subscriber that manipulates this segment incorrectly is exhibiting a bug, not crossing a security boundary.

2. **Malicious or untrusted application configuration (YAML):** Loading attacker-controlled YAML via `YAML::Load` in `src/config/io.cpp`, or Holoinfer's `YAML::LoadFile` paths (`modules/inference/operators/inference/inference_yaml.cpp`, `modules/inference/src/utils/infer_utils.cpp`), can lead to denial of service, unexpected operator wiring, or unsafe parameters if the deployer does not restrict who can write configuration files.

3. **Untrusted models and TensorRT engine files:** Holoinfer's TensorRT backend (`modules/inference/src/infer/trt/core.cpp`) parses ONNX models and calls `deserializeCudaEngine` on engine files read from caller-supplied or generated paths. A malformed or malicious model or engine (including one with custom plugins) can trigger vulnerabilities in TensorRT or the CUDA stack. Because generated engines are written next to the source model and reused, an attacker with write access to model directories can substitute models or pre-built engines.

4. **Supply chain and build-time behavior:** Dependencies fetched by `cmake/deps/*.cmake` (with local patches under `cmake/deps/patches/`), datasets downloaded by default through `HOLOSCAN_DOWNLOAD_DATASETS`, optional external components such as Holoscan Sensor Bridge and Camera (`cmake/external/`), and container build contexts increase exposure to compromised mirrors or tampered archives if builds are not pinned, verified, and run in trusted environments.

5. **Sensitive data in logs:** The spdlog-based logger (`src/logger/`) records operator names, file paths (for example Holoinfer model and engine paths), and runtime diagnostics. In regulated or multi-tenant environments, logs must be access-controlled. The experimental WebTuner's default announcement also writes its bootstrap URL to the INFO log; that URL is an operator convenience of the development tool (see Accepted Risks).

6. **GPU / native code faults affecting isolation:** Bugs in CUDA operators, Vulkan presentation paths, or Python/C++ boundary code could corrupt memory or affect process stability; impact is generally bounded by the host OS process unless the platform provides stronger isolation.

7. **Local Tensor Sidecar Descriptor Forgery**: Process-local Tensor and Tensor-field channels realized through HoloMQ carry a same-process sidecar descriptor in an iceoryx2 shared-memory payload. The sidecar token identifies a record slot and its
generation is sequential; these values are not secret or authenticated. A hostile same-host process that can join the same iceoryx2 service as a compatible publisher, or modify the relevant shared-memory resources, can forge or replay a descriptor delivered to an application's legitimate subscriber.

Successful exploitation can associate a transport notification with the wrong live Tensor, consume another sample's unread claim, lose or reorder samples, retain or exhaust sidecar slots, and cause denial of service. Existing reader and generation checks make a straightforward use-after-free unlikely. This is a local integrity and availability issue, not a remote execution
issue.

Cross-process and external-topic Tensor endpoints use HoloMQ `BufferHandle` descriptors rather than same-process sidecar tokens, so an ordinary external-topic peer cannot directly exercise this issue through the supported API. Exposure depends on local IPC permissions. Deploy applications under a dedicated OS identity or container with an isolated IPC namespace, restrict access to iceoryx2 shared-memory resources and internal execution-plan artifacts, and do not colocate untrusted processes inside that boundary.

### Accepted Risks

Previously triaged threats retained by team decision:

- **Experimental WebTuner parameter control:** The WebTuner is a development tool for runtime parameter changes, assumed to run on a trusted network with the person operating the application. It listens on loopback only, and only after `WebTuner::start()` or `run_with_tuner()`. On that network, local processes and readers of the application log are treated as the operator. The bootstrap path is what obtains the cookie (`GET /__holoscan/tuner/v1/<scope_id>/` checks `Host` and returns the secret), the default `kLogOrigin` announcement writes that path to the INFO log, the socket has no peer-UID check, and the `Origin` check constrains browsers. Guessing the 128-bit `scope_id` or the 256-bit cookie from the port alone (for example via `/proc/net/tcp`) is infeasible. Parameter changes stay inside the accepted `ExecutionPlan`. — *Accepted (2026-11-13): development tool for a trusted network, outside the production threat model. Publishing or forwarding the listener beyond that network is outside its intended use. Builds that must omit the tool use `-DHOLOSCAN_BUILD_EXPERIMENTAL_PARAMS_WEB_TUNER=OFF`.*

### Critical Security Assumptions

- **Trusted operators and application code:** The SDK does not sandbox user-written operators or Python code; it assumes the application author and runtime operator are trusted, or that the deployer enforces isolation (e.g., separate containers or machines).

- **Trusted configuration and model artifacts:** Configuration files, ONNX models, serialized TensorRT engines, and shared libraries are assumed to come from trusted sources or to be integrity-checked by the deployer; the SDK does not implement a full code-signing or model attestation workflow.

- **No remote exposure of local listeners:** The SDK's listeners (HoloMQ's Unix-domain socket and the WebTuner's loopback TCP socket) are designed for same-host use only and provide no TLS. Deployers must not forward, proxy, or publish them to other hosts; doing so places them outside their documented trust boundary.

- **WebTuner runs on a trusted network:** The experimental WebTuner is a development tool. It assumes a trusted network shared with the person running the application, where local processes and readers of the application log are that operator. It is outside the production security boundary. Its listener is loopback-only and has no TLS; forwarding it onto a wider network leaves the intended environment.

- **Correct and patched platform stack:** The SDK assumes a patched OS, NVIDIA GPU drivers, CUDA, Vulkan loader/validation layers (as appropriate), and third-party runtimes and libraries (TensorRT, iceoryx2, yaml-cpp, spdlog, etc.) as supplied by the platform or container image maintainer.

- **Host OS enforcement:** Process isolation and file permissions are assumed to be set correctly so that non-privileged users cannot modify binaries, models, or configs used by production pipelines.

- **Physical and administrative security:** Devices running Holoscan in embedded or edge scenarios are assumed to be physically secured and administratively controlled where loss of the device would imply compromise of local data regardless of SDK behavior.

- **HoloMQ cooperative same-UID process model:** HoloMQ's IPC design — POSIX shared memory for tensor payloads and ref counts, Unix domain sockets for CUDA VMM fd distribution — assumes all participating processes run as the same OS user and are cooperative parts of the same application. The fd-pass server enforces a UID match via `SO_PEERCRED` before accepting any connection or distributing a file descriptor. Within this boundary, the shared-memory ref-count segment is mapped read-write into subscribers by design; a subscriber that releases a ref count prematurely or crashes without releasing is a subscriber defect (correctness or liveness issue), not a security violation. Deployments that place mutually untrusted code in subscriber roles must provide external process isolation (separate containers, separate OS users, or a hypervisor boundary) rather than relying on HoloMQ's IPC layer for that isolation.

---

For general bug reports and feature requests that are **not** security-sensitive, use the [Holoscan SDK GitHub Issues](https://github.com/nvidia-holoscan/holoscan-sdk/issues) as described in the project README.
