//! `RuntimeActionId::FileLease` (35): plugin-side access to the process-wide
//! region lease table, so extension coordination can reserve line ranges
//! instead of whole files.
//!
//! Paths arrive as `path#<start>-<end>` (1-based inclusive), `path` (whole
//! file), or `path#fn:<symbol>`; symbol form is resolved by the
//! extension layer (which knows its own parser) into a concrete range before it
//! reaches the tools layer. A claim is all-or-nothing: either every range is
//! granted or the call reports the first conflict and grants nothing.
//!
//! The actor is host-derived, exactly like the native `lease` tool, so a worker
//! cannot claim or release a sibling's region by naming it.

use rpi_tools::region_leases::{current_actor, global as region_leases, RegionLease};
use serde_json::{json, Value};

/// `path#<start>-<end>` or plain `path`.
///
/// `path#fn:<symbol>` stays unresolved here: the extension resolves its own
/// symbol syntax and passes the concrete lines.
pub fn parse_range_spec(spec: &str) -> Result<(String, usize, usize), String> {
    let (path, range) = match spec.rsplit_once('#') {
        Some((path, range)) => (path, range),
        None => return Err(format!("range spec `{spec}` must be path#start-end")),
    };
    if path.trim().is_empty() {
        return Err(format!("range spec `{spec}` is missing its path"));
    }
    if range.trim().is_empty() {
        // `path#` means the whole file, not an error.
        return Ok((path.to_string(), 1, usize::MAX));
    }
    if let Some(symbol) = range.strip_prefix("fn:") {
        return Err(format!(
            "symbol range `{symbol}` is unresolved; resolve it to concrete lines first"
        ));
    }
    // `path#` expands to (1, usize::MAX); when that whole-file spec round-trips
    // through formatting, the huge end must still mean "the whole file" rather
    // than fail the line-number parse.
    if range == format!("1-{}", usize::MAX) {
        return Ok((path.to_string(), 1, usize::MAX));
    }
    let (start, end) = range
        .split_once('-')
        .ok_or_else(|| format!("range `{range}` must look like start-end"))?;
    let start: usize = start
        .trim()
        .parse()
        .map_err(|_| format!("invalid start line in `{range}`"))?;
    let end: usize = end
        .trim()
        .parse()
        .map_err(|_| format!("invalid end line in `{range}`"))?;
    if start == 0 {
        return Err(format!(
            "start line in `{range}` is 1-based and must be >= 1"
        ));
    }
    if end < start {
        return Err(format!("end line {end} must be >= start line {start}"));
    }
    Ok((path.to_string(), start, end))
}

/// Stamp the host-owned actor into a FileLease request.
///
/// A runtime action is dispatched on its own task, where the tool's execution
/// scope no longer exists, so the bridge passes the actor it captured when the
/// invocation was created. Any plugin-supplied `actor` is overwritten: a worker
/// must not name itself.
pub fn with_host_actor(mut args: Value, actor: Option<&str>) -> Value {
    if let Some(object) = args.as_object_mut() {
        match actor {
            Some(actor) => {
                object.insert("actor".into(), Value::String(actor.to_string()));
            }
            None => {
                object.remove("actor");
            }
        }
    }
    args
}

/// Host-owned handler for action 35.
pub fn handle_file_lease(args: Value) -> Result<Value, String> {
    let op = args.get("op").and_then(Value::as_str).unwrap_or("acquire");
    let cwd = args.get("cwd").and_then(Value::as_str);
    // The bridge stamps the host-captured actor; without it (a native in-process
    // call) the ambient execution scope decides.
    let actor = args
        .get("actor")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(current_actor);
    let leases = region_leases();

    let paths = |args: &Value| -> Vec<String> {
        args.get("paths")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };

    match op {
        "acquire" => {
            let specs = paths(&args);
            if specs.is_empty() {
                return Err("FileLease acquire requires `paths`".into());
            }
            let intent = args.get("intent").and_then(Value::as_str);
            let mut resolved = Vec::new();
            for spec in &specs {
                let (path, start, end) = parse_range_spec(spec)?;
                let path = resolve_path(cwd, &path);
                resolved.push((path, start, end));
            }
            // All-or-nothing: check every range before granting any.
            for (path, start, end) in &resolved {
                if let Err(conflict) = leases.check(&actor, path, *start, *end) {
                    return Ok(json!({
                        "op": "acquire",
                        "granted": false,
                        "actor": actor,
                        "path": path,
                        "start": start,
                        "end": end,
                        "conflict": conflict,
                    }));
                }
            }
            let mut granted = Vec::new();
            for (path, start, end) in &resolved {
                match leases.acquire(&actor, path, *start, *end, intent) {
                    Ok(lease) => granted.push(lease),
                    Err(conflict) => {
                        // Another actor won a race between the check and the
                        // grant; undo what this call already took.
                        for (path, start, end) in &resolved {
                            let _ = leases.release(&actor, path, Some((*start, *end)));
                        }
                        return Ok(json!({
                            "op": "acquire",
                            "granted": false,
                            "actor": actor,
                            "conflict": conflict,
                        }));
                    }
                }
            }
            Ok(json!({
                "op": "acquire",
                "granted": true,
                "actor": actor,
                "leases": granted,
            }))
        }
        "release" => {
            let specs = paths(&args);
            if specs.is_empty() {
                return Err("FileLease release requires `paths`".into());
            }
            let mut released = 0;
            for spec in &specs {
                let (path, start, end) = parse_range_spec(spec)?;
                let path = resolve_path(cwd, &path);
                // A ranged spec releases only its own overlap; `path#` (whole
                // file) drops every lease this actor holds on the path.
                let range = if start == 1 && end == usize::MAX {
                    None
                } else {
                    Some((start, end))
                };
                released += leases.release(&actor, &path, range);
            }
            Ok(json!({
                "op": "release",
                "actor": actor,
                "released": released,
            }))
        }
        "renew" => {
            let specs = paths(&args);
            if specs.is_empty() {
                return Err("FileLease renew requires `paths`".into());
            }
            let mut renewed = 0;
            for spec in &specs {
                let (path, _, _) = parse_range_spec(spec)?;
                let path = resolve_path(cwd, &path);
                renewed += leases.renew(&actor, &path);
            }
            Ok(json!({
                "op": "renew",
                "actor": actor,
                "renewed": renewed,
            }))
        }
        "list" => {
            let path = args
                .get("path")
                .and_then(Value::as_str)
                .map(|path| resolve_path(cwd, path));
            let active: Vec<RegionLease> = leases.list(path.as_deref());
            Ok(json!({
                "op": "list",
                "actor": actor,
                "leases": active,
            }))
        }
        other => Err(format!("unknown FileLease op `{other}`")),
    }
}

fn resolve_path(cwd: Option<&str>, path: &str) -> String {
    let path = std::path::Path::new(path);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(cwd) = cwd {
        std::path::Path::new(cwd).join(path)
    } else {
        path.to_path_buf()
    };
    // The native `lease` tool and `edit`/`write` key the table by the
    // environment's absolute path, which is canonical on macOS (`/private/tmp`
    // for `/tmp`). A plugin that passes a relative path plus `cwd` must land on
    // the same key, or the two tables silently disagree and enforcement stops
    // working. Missing files have nothing to canonicalize, so the joined path is
    // used as-is — exactly what the native resolver returns for them too.
    std::fs::canonicalize(&joined)
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| joined.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The region lease table is process-global and shared with other crates'
    /// tests, so lease tests in this binary must not run concurrently.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clear_leases() -> std::sync::MutexGuard<'static, ()> {
        let guard = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        rpi_tools::region_leases::global().clear();
        guard
    }

    fn as_actor(actor: &str, f: impl FnOnce() -> Result<Value, String>) -> Result<Value, String> {
        // The handler reads the actor from the task-local execution scope.
        let scope = std::sync::Arc::new(
            rpi_agent::tool_execution_scope::ToolExecutionScope::with_context(
                serde_json::json!({ "nativeDurableActor": actor }),
            ),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(scope.run(async move { f() }))
    }

    #[test]
    fn acquire_release_and_conflicts_use_the_host_actor() {
        let _guard = clear_leases();
        let granted = as_actor("worker-a", || {
            handle_file_lease(json!({
                "op": "acquire",
                "paths": ["src/parse.rs#10-20"],
                "intent": "parser"
            }))
        })
        .unwrap();
        assert_eq!(granted["granted"], json!(true));
        assert_eq!(granted["actor"], json!("worker-a"));
        assert_eq!(granted["leases"][0]["start"], json!(10));

        // A disjoint region from another actor is granted; an intersecting one is
        // refused with the holder, without changing the table.
        let disjoint = as_actor("worker-b", || {
            handle_file_lease(json!({"op": "acquire", "paths": ["src/parse.rs#30-40"]}))
        })
        .unwrap();
        assert_eq!(disjoint["granted"], json!(true));
        let conflict = as_actor("worker-b", || {
            handle_file_lease(json!({"op": "acquire", "paths": ["src/parse.rs#20-25"]}))
        })
        .unwrap();
        assert_eq!(conflict["granted"], json!(false));
        assert_eq!(conflict["conflict"]["holder"], json!("worker-a"));
        assert_eq!(conflict["conflict"]["intent"], json!("parser"));

        let listed = as_actor("worker-b", || {
            handle_file_lease(json!({"op": "list", "path": "src/parse.rs"}))
        })
        .unwrap();
        assert_eq!(listed["leases"].as_array().unwrap().len(), 2);

        // Only the holder releases: another actor releases nothing, and it may
        // not drop a sibling's lease either.
        let foreign = as_actor("worker-b", || {
            handle_file_lease(json!({"op": "release", "paths": ["src/parse.rs#10-20"]}))
        })
        .unwrap();
        assert_eq!(foreign["released"], json!(0), "{foreign}");
        let remaining = as_actor("worker-a", || {
            handle_file_lease(json!({"op": "list", "path": "src/parse.rs"}))
        })
        .unwrap();
        assert_eq!(remaining["leases"].as_array().unwrap().len(), 2);
        let released = as_actor("worker-a", || {
            handle_file_lease(json!({"op": "release", "paths": ["src/parse.rs#10-20"]}))
        })
        .unwrap();
        assert_eq!(released["released"], json!(1));
    }

    #[test]
    fn a_bridge_supplied_actor_wins_over_the_ambient_scope() {
        let _guard = clear_leases();
        // No execution scope here: this mimics the action dispatch task. The
        // bridge-captured actor must still own the lease, or two workers would
        // appear as one "main" actor and silently take over each other's ranges.
        let granted = handle_file_lease(with_host_actor(
            json!({"op": "acquire", "paths": ["actor-check.txt#1-2"]}),
            Some("child-xyz"),
        ))
        .unwrap();
        assert_eq!(granted["granted"], json!(true));
        assert_eq!(granted["actor"], json!("child-xyz"));

        let conflict = handle_file_lease(with_host_actor(
            json!({"op": "acquire", "paths": ["actor-check.txt#2-3"]}),
            Some("child-other"),
        ))
        .unwrap();
        assert_eq!(conflict["granted"], json!(false));
        assert_eq!(conflict["conflict"]["holder"], json!("child-xyz"));

        // A plugin-supplied actor that the bridge did not stamp is stripped, so
        // it falls back to the ambient actor instead of spoofing a sibling.
        let spoofed = handle_file_lease(with_host_actor(
            json!({"op": "acquire", "paths": ["actor-check.txt#1-2"], "actor": "child-xyz"}),
            None,
        ))
        .unwrap();
        assert_eq!(spoofed["actor"], json!("main"));
    }

    #[test]
    fn a_relative_path_with_cwd_keys_the_same_lease_as_its_absolute_path() {
        let _guard = clear_leases();
        let dir = std::env::temp_dir().join(format!("rpi-lease-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("note.txt");
        std::fs::write(&file, "alpha\nbeta\n").unwrap();
        let canonical = std::fs::canonicalize(&file).unwrap();
        let cwd = dir.to_string_lossy().into_owned();

        // A plugin forwards a relative path plus cwd; the native tools see the
        // environment's absolute path. Both must land on one key or enforcement
        // silently stops working (found by a real-host run).
        let granted = as_actor("plugin-a", || {
            handle_file_lease(json!({
                "op": "acquire",
                "paths": ["note.txt#1-2"],
                "cwd": cwd,
            }))
        })
        .unwrap();
        assert_eq!(granted["granted"], json!(true));
        assert_eq!(
            granted["leases"][0]["path"],
            json!(canonical.to_string_lossy())
        );

        let conflict = as_actor("native-b", || {
            handle_file_lease(json!({
                "op": "acquire",
                "paths": [format!("{}#2-3", canonical.to_string_lossy())],
            }))
        })
        .unwrap();
        assert_eq!(conflict["granted"], json!(false));
        assert_eq!(conflict["conflict"]["holder"], json!("plugin-a"));

        drop(_guard);
        clear_leases();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_invalid_range_is_an_error_not_a_lease() {
        let _guard = clear_leases();
        let error = as_actor("worker-a", || {
            handle_file_lease(json!({"op": "acquire", "paths": ["src/parse.rs#0-4"]}))
        })
        .unwrap_err();
        assert!(error.contains("1-based"), "{error}");
        let missing =
            as_actor("worker-a", || handle_file_lease(json!({"op": "acquire"}))).unwrap_err();
        assert!(missing.contains("paths"), "{missing}");
    }

    #[test]
    fn range_specs_parse_and_reject_bad_input() {
        assert_eq!(
            parse_range_spec("src/parse.rs#10-20").unwrap(),
            ("src/parse.rs".into(), 10, 20)
        );
        assert_eq!(
            parse_range_spec("src/parse.rs#").unwrap(),
            ("src/parse.rs".into(), 1, usize::MAX)
        );
        assert!(parse_range_spec("src/parse.rs#fn:parse").is_err());
        assert!(parse_range_spec("no-range").is_err());
        assert!(parse_range_spec("src/parse.rs#0-4").is_err());
        assert!(parse_range_spec("src/parse.rs#9-4").is_err());
        assert!(parse_range_spec("#1-4").is_err());
    }
}
