---
name: xlsynth-crate-environment-dependencies
description: Apply when implementing or reviewing xlsynth-crate changes that could add external binaries, scripts, or host setup to builds, libraries, CLI commands, tests, benchmarks, or CI.
---

# Minimize host requirements

A tool installed on a developer's machine or in one CI job is not necessarily available to users or other jobs.

**Builds, libraries, and CLI.** Prefer existing in-process Rust APIs or the pinned libxls API where already used. Avoid making ordinary use depend on new executables, interpreters, downloads, or environment variables. When an operation specifically needs an external tool, keep the requirement local to that operation, reuse the existing tool adapter, and report missing prerequisites clearly.

**Tests.** Prefer Rust fixtures, golden files, PIR evaluation, or Vastly when they exercise the intended behavior. A fake executable can test invocation plumbing. To check a real tool's behavior, reuse the appropriate [external-tool test suite](../../../README.md#external-tool-tests), such as `iverilog-tests` or `yosys-tests`. A selected suite must fail clearly if its tool is missing, not silently pass. Test flags should not gate runtime APIs.

**CI.** Check the crate manifest and the [jobs that run the affected tests](../../../.github/workflows/ci.yml). Verify the installed versions, plugins, and enabled features in those jobs. If a new prerequisite seems necessary, explain why the existing tools are insufficient and discuss the tradeoff before expanding the CI setup.

**Benchmarks.** Keep one-off measurement tooling outside the repo. Report reproducible inputs, commands, tool versions, and results. For a maintained benchmark, prefer the workspace's Rust facilities over introducing a Python benchmark script.
