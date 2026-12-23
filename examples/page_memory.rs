//! Measures process RSS and internal VM memory breakdown across a small page lifecycle.
//!
//! Checkpoints:
//! 1. Baseline (before `Realm::with_config`)
//! 2. After `Realm::with_config` (64 MiB cap, `hot_threshold = 4096`)
//! 3. After running a short SPA-like DOM/closure/string workload
//! 4. After `realm.collect_garbage()`

use ecmar::{EcmaResult, MemoryBreakdown, Realm, VmConfig};

/// Reads `VmRSS` and `RssAnon` in KiB from `/proc/self/status` on Linux.
fn read_proc_rss_kib() -> (Option<u64>, Option<u64>) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut vm_rss = None;
    let mut rss_anon = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            vm_rss = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("RssAnon:") {
            rss_anon = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    (vm_rss, rss_anon)
}

fn fmt_kib_mib(bytes: u64) -> String {
    let kib = bytes as f64 / 1024.0;
    let mib = kib / 1024.0;
    format!("{kib:.1} KiB ({mib:.2} MiB)")
}

fn print_rss(label: &str) {
    let (vm_rss, rss_anon) = read_proc_rss_kib();
    println!("=== {label} ===");
    match vm_rss {
        Some(k) => println!("  VmRSS:   {k} KiB ({:.2} MiB)", k as f64 / 1024.0),
        None => println!("  VmRSS:   n/a"),
    }
    match rss_anon {
        Some(k) => println!("  RssAnon: {k} KiB ({:.2} MiB)", k as f64 / 1024.0),
        None => println!("  RssAnon: n/a"),
    }
}

fn print_breakdown(m: MemoryBreakdown) {
    println!(
        "  arena_blocks_count:      {} / {} total",
        m.arena_blocks_count, m.arena_total_blocks
    );
    println!(
        "  arena_capacity_bytes:    {}",
        fmt_kib_mib(m.arena_capacity_bytes)
    );
    println!(
        "  arena_committed_bytes:   {}",
        fmt_kib_mib(m.arena_committed_bytes)
    );
    println!(
        "  arena_meta_bytes:        {}",
        fmt_kib_mib(m.arena_meta_bytes)
    );
    println!(
        "  arena_live_bytes:        {}",
        fmt_kib_mib(m.arena_live_bytes)
    );
    println!(
        "  side_tables_bytes:       {}",
        fmt_kib_mib(m.side_tables_bytes as u64)
    );
    println!(
        "  embedder_slots_cap_bytes:{}",
        fmt_kib_mib(m.embedder_slots_cap_bytes as u64)
    );
    println!(
        "  reg_stack_cap_bytes:     {}",
        fmt_kib_mib(m.reg_stack_cap_bytes as u64)
    );
    println!(
        "  compiled_code_bytes:     {}",
        fmt_kib_mib(m.compiled_code_bytes as u64)
    );
    println!("  shapes_count:            {}", m.shapes_count);
    println!("  gc_count:                {}", m.gc_count);
}

const PAGE_SCRIPT: &str = r##"
function createElement(tag, props, children) {
    return {
        tag: tag,
        props: props || {},
        children: children || [],
        listeners: [],
        style: { display: "block", color: "#222" },
        addListener: function(name, fn) {
            this.listeners.push({ name: name, fn: fn });
        }
    };
}

function renderList(count, seed) {
    const items = [];
    for (let i = 0; i < count; i++) {
        const id = "item-" + seed + "-" + i;
        const label = "Row #" + i + " value=" + ((i * 31 + seed) % 997);
        const node = createElement(
            "li",
            { id: id, className: i % 2 === 0 ? "row even" : "row odd", dataIndex: i },
            [createElement("span", { className: "title" }, [label])]
        );
        node.addListener("click", function() {
            return id + ":" + label;
        });
        items.push(node);
    }
    return createElement("ul", { className: "list", count: count }, items);
}

let tree = null;
for (let frame = 0; frame < 40; frame++) {
    tree = renderList(150, frame);
}
tree.children.length;
"##;

fn main() -> EcmaResult<()> {
    print_rss("1. Baseline (before Realm::with_config)");

    let config = VmConfig {
        max_heap_bytes: 64 * 1024 * 1024,
        hot_threshold: 4096,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(config)?;
    print_rss("2. After Realm::with_config (64 MiB, hot_threshold=4096)");
    print_breakdown(realm.memory_breakdown());

    let result = realm.eval(PAGE_SCRIPT)?;
    println!("  (script result: {})", realm.format_value(result));
    print_rss("3. After page script");
    print_breakdown(realm.memory_breakdown());

    let reclaimed = realm.collect_garbage();
    println!("  (collect_garbage reclaimed: {reclaimed} bytes)");
    print_rss("4. After full GC");
    print_breakdown(realm.memory_breakdown());

    Ok(())
}
