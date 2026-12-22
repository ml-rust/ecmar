# Reporting security issues

Use [GitHub private vulnerability reporting](https://github.com/ml-rust/ecmar/security/advisories/new) if available. If the form is unavailable, open an issue requesting a private contact channel without including vulnerability details.

In the private report, include the affected revision, Rust version, OS, CPU architecture, enabled features, and a minimal reproducer. Describe what you expected and what happened. Remove credentials and private data.

## Running untrusted scripts

Treat ecmar as experimental. Fuel and heap accounting alone cannot guarantee isolation. Run untrusted scripts in a separate process with OS resource limits and restrict its access to files, network, and host callbacks. The default build enables regular expression JIT compilation through regexr. The optional `jit` feature also enables native code generation for JavaScript.
