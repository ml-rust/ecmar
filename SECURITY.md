# Running scripts and reporting security issues

## Can I run JavaScript from strangers?

Treat ecmar as experimental. The examples run trusted code in the same process as the Rust application. Creating a fresh realm gives the script separate variables, but a process crash still affects every realm and the host.

A script can call any Rust function you expose to it. For example, a callback that reads a file on request gives JavaScript access to whatever files that callback accepts. Limit the operations available to each script and check arguments in Rust.

Three controls help an application manage work.

- **Fuel** limits work such as loop iterations and function calls. It cannot interrupt a Rust callback that blocks indefinitely.
- **A watchdog** lets the host check a deadline when the engine calls back. The host must handle cancellation of its own operations.
- **A heap limit** caps memory tracked by the engine. Other allocations still contribute to the process's memory use.

For untrusted input, use a separate process with operating system restrictions on resources, files and network access. Do not rely on these engine controls alone. Deep recursion can exhaust a thread's stack before the engine returns an error.

If your environment restricts executable memory, account for both kinds of native compilation. The default build enables it for regular expressions through `regexr`. The optional `jit` feature also enables it for JavaScript.

## Report a possible vulnerability privately

Use [GitHub private vulnerability reporting](https://github.com/ml-rust/ecmar/security/advisories/new) if available. If the form is unavailable, open an issue requesting a private contact channel without including vulnerability details.

In the private report, include the affected revision, Rust version, operating system, processor architecture, enabled features and a small example. Describe what you expected and what happened. Remove credentials and private data.
