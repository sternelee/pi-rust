//! Region leases: each host actor reserves a line range before editing, the
//! native tools refuse to touch another actor's range, and edits shift other
//! leases by their line delta.

use std::sync::{Arc, Mutex, MutexGuard};

use rpi_agent::agent_tool::AgentTool;
use rpi_agent::error::AgentError;
use rpi_tools::{
    create_edit_tool, create_lease_tool, create_write_tool, region_leases, ExecutionToolContext,
    FileSystem, InMemoryExecutionEnv,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

/// The lease registry is process-global; tests in this binary must not overlap.
static SERIAL: Mutex<()> = Mutex::new(());

fn isolated() -> MutexGuard<'static, ()> {
    let guard = SERIAL.lock().unwrap_or_else(|poison| poison.into_inner());
    region_leases().clear();
    guard
}

fn fresh_context() -> (Arc<InMemoryExecutionEnv>, ExecutionToolContext) {
    let env = Arc::new(InMemoryExecutionEnv::with_cwd("/tmp/work".into()));
    let env_dyn: Arc<dyn rpi_tools::ExecutionEnv> = env.clone();
    let mut_env: Arc<dyn rpi_tools::MutatingEnv> = env.clone();
    let ctx = ExecutionToolContext::new(env_dyn, Some(mut_env));
    (env, ctx)
}

async fn seed(env: &InMemoryExecutionEnv, path: &str, content: &str) {
    let abs = env.absolute_path(path, None).await.unwrap();
    env.seed_file(&abs.to_string_lossy(), content.as_bytes().to_vec())
        .await;
}

async fn text(env: &InMemoryExecutionEnv, path: &str) -> String {
    let abs = env.absolute_path(path, None).await.unwrap();
    env.read_text_file(&abs.to_string_lossy(), None)
        .await
        .unwrap()
}

/// Run one tool call as a host actor, the way an independent run sees its own
/// `nativeDurableActor` in the execution scope.
async fn as_actor(
    actor: &str,
    tool: Arc<dyn AgentTool>,
    params: serde_json::Value,
) -> Result<rpi_agent::types::AgentToolResult, AgentError> {
    let scope = Arc::new(
        rpi_agent::tool_execution_scope::ToolExecutionScope::with_context(
            json!({ "nativeDurableActor": actor }),
        ),
    );
    scope
        .run(async move {
            tool.execute("call", params, CancellationToken::new(), Arc::new(|_| ()))
                .await
        })
        .await
}

fn message(result: &rpi_agent::types::AgentToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|block| match block {
            rpi_agent::types::TextContentOrImage::Text(text) => Some(text.text.clone()),
            _ => None,
        })
        .collect()
}

fn tool_error(result: Result<rpi_agent::types::AgentToolResult, AgentError>) -> String {
    match result.expect_err("call must fail") {
        AgentError::Tool(message) => message,
        other => panic!("expected a tool error, got {other:?}"),
    }
}

fn source(lines: usize) -> String {
    (1..=lines).map(|index| format!("line {index}\n")).collect()
}

#[tokio::test]
async fn a_region_lease_blocks_other_actors_inside_it_and_allows_outside() {
    let _guard = isolated();
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", &source(8)).await;

    let granted = as_actor(
        "worker-a",
        create_lease_tool(&ctx),
        json!({ "path": "note.txt", "start": 2, "end": 4, "intent": "rewriting the parser" }),
    )
    .await
    .unwrap();
    assert_eq!(granted.details["granted"], json!(true));
    assert_eq!(granted.details["actor"], json!("worker-a"));

    // Outside the held range: fine, even for another actor.
    as_actor(
        "worker-b",
        create_edit_tool(&ctx),
        json!({ "path": "note.txt", "edits": [{ "oldText": "line 7\n", "newText": "LINE SEVEN\n" }] }),
    )
    .await
    .expect("an edit outside the held range succeeds");

    // Inside the held range: refused before writing.
    let error = tool_error(
        as_actor(
            "worker-b",
            create_edit_tool(&ctx),
            json!({ "path": "note.txt", "edits": [{ "oldText": "line 3\n", "newText": "LINE THREE\n" }] }),
        )
        .await,
    );
    assert!(error.contains("Lease conflict"), "{error}");
    assert!(error.contains("worker-a"), "{error}");
    assert!(error.contains("2-4"), "{error}");
    assert!(text(&env, "note.txt").await.contains("line 3\n"));

    // The holder itself may edit inside its own lease.
    as_actor(
        "worker-a",
        create_edit_tool(&ctx),
        json!({ "path": "note.txt", "edits": [{ "oldText": "line 3\n", "newText": "LINE THREE\n" }] }),
    )
    .await
    .expect("the holder edits its own region");
    assert!(text(&env, "note.txt").await.contains("LINE THREE\n"));

    // Another actor cannot release the lease...
    let foreign = as_actor(
        "worker-b",
        create_lease_tool(&ctx),
        json!({ "path": "note.txt", "release": true }),
    )
    .await
    .unwrap();
    assert_eq!(foreign.details["released"], json!(0));

    // ...but the holder can, after which the region is free.
    let released = as_actor(
        "worker-a",
        create_lease_tool(&ctx),
        json!({ "path": "note.txt", "release": true }),
    )
    .await
    .unwrap();
    assert_eq!(released.details["released"], json!(1));
    as_actor(
        "worker-b",
        create_edit_tool(&ctx),
        json!({ "path": "note.txt", "edits": [{ "oldText": "line 4\n", "newText": "LINE FOUR BY B\n" }] }),
    )
    .await
    .expect("a released region blocks nobody");
    assert!(text(&env, "note.txt").await.contains("LINE FOUR BY B\n"));
}

#[tokio::test]
async fn two_workers_can_lease_disjoint_regions_of_one_file() {
    let _guard = isolated();
    let (_env, ctx) = fresh_context();
    let first = as_actor(
        "worker-a",
        create_lease_tool(&ctx),
        json!({ "path": "a.txt", "start": 1, "end": 3 }),
    )
    .await
    .unwrap();
    let second = as_actor(
        "worker-b",
        create_lease_tool(&ctx),
        json!({ "path": "a.txt", "start": 5, "end": 7 }),
    )
    .await
    .unwrap();
    assert_eq!(first.details["granted"], json!(true));
    assert_eq!(second.details["granted"], json!(true));

    // Overlapping claim is reported as a conflict result (not an error).
    let overlapping = as_actor(
        "worker-b",
        create_lease_tool(&ctx),
        json!({ "path": "a.txt", "start": 3, "end": 4 }),
    )
    .await
    .unwrap();
    assert_eq!(overlapping.details["granted"], json!(false));
    assert_eq!(overlapping.details["conflict"]["holder"], json!("worker-a"));
    assert!(message(&overlapping).contains("Lease conflict"));
    assert!(message(&overlapping).contains("worker-a"));
}

#[tokio::test]
async fn an_edit_shifts_other_leases_by_its_line_delta() {
    let _guard = isolated();
    let (env, ctx) = fresh_context();
    seed(&env, "shift.txt", &source(6)).await;

    as_actor(
        "worker-b",
        create_lease_tool(&ctx),
        json!({ "path": "shift.txt", "start": 4, "end": 5, "intent": "b owns lines 4-5" }),
    )
    .await
    .unwrap();

    // worker-a inserts a line above worker-b's region.
    as_actor(
        "worker-a",
        create_edit_tool(&ctx),
        json!({ "path": "shift.txt", "edits": [{ "oldText": "line 1\n", "newText": "LINE ONE\ninserted\n" }] }),
    )
    .await
    .expect("an edit above the lease is allowed");

    // The lease moved from lines 4-5 to lines 5-6. Editing old line 4 ("line 4")
    // is now inside the shifted lease and must be refused.
    let error = tool_error(
        as_actor(
            "worker-a",
            create_edit_tool(&ctx),
            json!({ "path": "shift.txt", "edits": [{ "oldText": "line 4\n", "newText": "LINE FOUR\n" }] }),
        )
        .await,
    );
    assert!(error.contains("Lease conflict"), "{error}");
    assert!(
        error.contains("5-6"),
        "expected a shifted 5-6 range: {error}"
    );

    // Old line 2 (now line 3) is still outside the lease.
    as_actor(
        "worker-a",
        create_edit_tool(&ctx),
        json!({ "path": "shift.txt", "edits": [{ "oldText": "line 2\n", "newText": "LINE TWO\n" }] }),
    )
    .await
    .expect("a region outside the shifted lease stays editable");
}

#[tokio::test]
async fn a_whole_file_write_is_refused_while_another_actor_holds_a_region() {
    let _guard = isolated();
    let (env, ctx) = fresh_context();
    seed(&env, "whole.txt", &source(5)).await;

    as_actor(
        "worker-a",
        create_lease_tool(&ctx),
        json!({ "path": "whole.txt", "start": 2, "end": 3 }),
    )
    .await
    .unwrap();

    let error = tool_error(
        as_actor(
            "worker-b",
            create_write_tool(&ctx),
            json!({ "path": "whole.txt", "content": "replaced\n" }),
        )
        .await,
    );
    assert!(error.contains("Lease conflict"), "{error}");
    assert!(error.contains("worker-a"), "{error}");
    assert_eq!(text(&env, "whole.txt").await, source(5));

    // The holder itself may overwrite its own file.
    as_actor(
        "worker-a",
        create_write_tool(&ctx),
        json!({ "path": "whole.txt", "content": "replaced by holder\n" }),
    )
    .await
    .expect("the holder may write a file it leases");
    assert_eq!(text(&env, "whole.txt").await, "replaced by holder\n");
}

#[tokio::test]
async fn lease_tool_lists_active_leases_and_validates_ranges() {
    let _guard = isolated();
    let (_env, ctx) = fresh_context();

    as_actor(
        "worker-a",
        create_lease_tool(&ctx),
        json!({ "path": "list.txt", "start": 10, "end": 20, "intent": "parser" }),
    )
    .await
    .unwrap();

    let listed = as_actor("worker-b", create_lease_tool(&ctx), json!({ "list": true }))
        .await
        .unwrap();
    assert_eq!(listed.details["leases"].as_array().unwrap().len(), 1);
    assert_eq!(listed.details["leases"][0]["actor"], json!("worker-a"));
    assert_eq!(listed.details["leases"][0]["start"], json!(10));
    assert!(message(&listed).contains("10-20"));
    assert!(message(&listed).contains("worker-a"));
    assert!(message(&listed).contains("parser"));

    let missing_path = tool_error(as_actor("worker-b", create_lease_tool(&ctx), json!({})).await);
    assert!(missing_path.contains("path"), "{missing_path}");
    let zero_start = tool_error(
        as_actor(
            "worker-b",
            create_lease_tool(&ctx),
            json!({ "path": "x.txt", "start": 0, "end": 3 }),
        )
        .await,
    );
    assert!(zero_start.contains("1-based"), "{zero_start}");
    let inverted = tool_error(
        as_actor(
            "worker-b",
            create_lease_tool(&ctx),
            json!({ "path": "x.txt", "start": 9, "end": 3 }),
        )
        .await,
    );
    assert!(inverted.contains(">= `start`"), "{inverted}");
}
