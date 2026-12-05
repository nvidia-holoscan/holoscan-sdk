# Installed two-DSO resource proof

This private Linux/shared-SDK fixture builds two ordinary STABLE_ABI nanobind
extensions against installed public Core and Essential headers and targets. A
registers the canonical `Device` Python type once. A and B separately instantiate
native factory storage, the grouped-FD getter, and resource Condition storage from
the same C++ type definition and actual create/release/member values. Neither
extension reads private SDK descriptors or links a private SDK archive.

The behavior cases switch native declaration implementations at authoring,
compilation, and run replay. Graph authoring calls `setup`; the compiler calls
`contract` and creates Condition storage. Therefore A/A/B and B/B/A explicitly
compare compile-time Condition storage with another DSO's run-time declaration.
A/B/B and B/A/A also cover factory/FD author-to-compile replay. Per-phase counters
and distinct declaration function addresses identify the exercised providers.
Changing actual create/release functions or a Condition member remains a replay
error even when their behavior is equivalent. A nonempty secondary mixin, actual
receiver-address inequality, and distinct instance sentinels check receiver
adjustment; inheritance syntax alone is not the witness.

The hosted Python FD cases use `declare(..., resource=slot)` with the installed
provider's factory and no Arm hook. They select either the automatic default or
an external owner and verify owner identity, one creation, one consumed byte, and
release only for the default. This fixture explicitly installs the Essential
Python component; the separate Core-only factory fixture still excludes it.

Identity cases deliberately retain both modules. The separate lifetime subprocess
drops the application graph, plan, hosted type, provider modules, capsule, and
resource type while compute is held. It checks active supplier/type retention,
then public full wait, native release/destruction, and collection of supplier and
type. The existing private Core retirement observer only synchronizes completion
of already-admitted cleanup after session destruction, with the GIL released; it
is neither a provider API nor an application-required cleanup mechanism. This
proves SDK root release, not static descriptor destruction or `dlclose`.

The closure case records actual Core/Essential/readiness/A/B process mappings, installed
include/target paths, and native symbols from both unstripped private DSOs. The
Linux fixture links each DSO with an export map that exposes only its Python
initialization entry point, making its template definitions local even when an
SDK class has default visibility. The closure check requires defined local or
hidden instantiations in both DSOs; SDK symbol visibility is unchanged. The
genuine upstream nanobind package is installed into this fixture's own work tree.
No fixture extension, header, capsule, or executable is shipped. Static/non-Linux
configurations do not register this proof; their absence is not a passing result.
K2's separate helper-only incompatible-build/zero-dispatch test remains the
negative reverse-bridge proof; this fixture does not execute stale layouts.
