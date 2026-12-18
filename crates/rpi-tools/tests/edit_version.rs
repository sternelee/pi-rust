//! Versioned edits: `expectVersion` records the base the caller read. An edit
//! whose target text still matches the current content applies as a rebase;
//! one whose text no longer matches fails with the current version and the
//! current region to rebuild from. Without `expectVersion` nothing changes.

use std::sync::Arc;

use rpi_agent::agent_tool::AgentTool;
use rpi_agent::error::AgentError;
use rpi_tools::{
    create_edit_tool, create_read_tool, create_write_tool, ExecutionToolContext, FileSystem,
    InMemoryExecutionEnv,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

const SOURCE: &str = "fn a() {\n    one\n}\n\nfn b() {\n    two\n}\n";

fn fresh_context() -> (Arc<InMemoryExecutionEnv>, ExecutionToolContext) {
    let env = Arc::new(InMemoryExecutionEnv::with_cwd("/tmp/work".into()));
    let env_dyn: Arc<dyn rpi_tools::ExecutionEnv> = env.clone();
    let mut_env: Arc<dyn rpi_tools::MutatingEnv> = env.clone();
    let ctx = ExecutionToolContext::new(env_dyn, Some(mut_env));
    (env, ctx)
}

async fn run(
    tool: Arc<dyn AgentTool>,
    params: serde_json::Value,
) -> Result<rpi_agent::types::AgentToolResult, AgentError> {
    tool.execute("call", params, CancellationToken::new(), Arc::new(|_| ()))
        .await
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

/// The version `read` reports, learned the way a model learns it.
async fn read_version(ctx: &ExecutionToolContext, path: &str) -> String {
    let result = run(create_read_tool(ctx, None), json!({ "path": path }))
        .await
        .expect("read succeeds");
    result.details["version"].as_str().unwrap().to_string()
}

async fn edit(
    ctx: &ExecutionToolContext,
    path: &str,
    old_text: &str,
    new_text: &str,
    expect_version: Option<&str>,
) -> Result<rpi_agent::types::AgentToolResult, AgentError> {
    let mut params = json!({
        "path": path,
        "edits": [{ "oldText": old_text, "newText": new_text }],
    });
    if let Some(version) = expect_version {
        params["expectVersion"] = version.into();
    }
    run(create_edit_tool(ctx), params).await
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
    match result.expect_err("edit must fail") {
        AgentError::Tool(message) => message,
        other => panic!("expected a tool error, got {other:?}"),
    }
}

#[tokio::test]
async fn a_versioned_edit_reports_the_version_it_wrote() {
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", SOURCE).await;
    let base = read_version(&ctx, "note.txt").await;

    let result = edit(&ctx, "note.txt", "one", "1", Some(&base))
        .await
        .expect("matching version edits");
    assert_eq!(result.details["baseVersion"], json!(base));
    assert_eq!(
        result.details["version"].as_str().unwrap(),
        rpi_tools::content_version(text(&env, "note.txt").await.as_bytes())
    );
    assert!(result.details.get("rebased").is_none());
    assert!(!message(&result).contains("Rebased"));
}

#[tokio::test]
async fn a_stale_base_rebases_when_the_target_region_is_untouched() {
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", SOURCE).await;
    let base = read_version(&ctx, "note.txt").await;

    // Another worker rewrites a *different* function first.
    run(
        create_write_tool(&ctx),
        json!({ "path": "note.txt", "content": SOURCE.replace("two", "changed") }),
    )
    .await
    .unwrap();

    let result = edit(&ctx, "note.txt", "one", "updated", Some(&base))
        .await
        .expect("an untouched region still applies");
    assert_eq!(result.details["rebased"], json!(true));
    assert_eq!(result.details["baseVersion"], json!(base));
    let current = read_version(&ctx, "note.txt").await;
    assert_eq!(result.details["version"], json!(current));
    assert!(message(&result).contains("Rebased onto version"));

    let content = text(&env, "note.txt").await;
    assert!(content.contains("updated"), "{content}");
    assert!(content.contains("changed"), "{content}");
}

#[tokio::test]
async fn a_stale_base_with_unmatched_text_fails_with_the_current_version() {
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", SOURCE).await;
    let base = read_version(&ctx, "note.txt").await;

    run(
        create_write_tool(&ctx),
        json!({ "path": "note.txt", "content": SOURCE.replace("one", "zebra") }),
    )
    .await
    .unwrap();
    let current = read_version(&ctx, "note.txt").await;

    let error = tool_error(edit(&ctx, "note.txt", "one", "updated", Some(&base)).await);
    assert!(error.contains("Version conflict"), "{error}");
    assert!(error.contains(&base), "{error}");
    assert!(error.contains(&current), "{error}");
    assert!(error.contains("another writer"), "{error}");
    // The recovery instruction points at the version to retry with.
    assert!(
        error.contains(&format!("expectVersion {current}")),
        "{error}"
    );
    assert_eq!(text(&env, "note.txt").await, SOURCE.replace("one", "zebra"));
    // The diagnostic must carry the current text, so the retry needs no re-read.
    assert!(error.contains("zebra"), "{error}");
}

#[tokio::test]
async fn a_matching_version_with_bad_text_keeps_the_plain_error() {
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", SOURCE).await;
    let base = read_version(&ctx, "note.txt").await;

    let error = tool_error(edit(&ctx, "note.txt", "not present", "x", Some(&base)).await);
    assert!(error.contains("Could not find"), "{error}");
    assert!(!error.contains("Version conflict"), "{error}");
}

#[tokio::test]
async fn concurrent_disjoint_edits_both_land() {
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", SOURCE).await;
    let base = read_version(&ctx, "note.txt").await;

    let ctx = Arc::new(ctx);
    let mut tasks = Vec::new();
    for (old, new) in [("one", "first"), ("two", "second")] {
        let ctx = ctx.clone();
        let base = base.clone();
        tasks.push(tokio::spawn(async move {
            edit(&ctx, "note.txt", old, new, Some(&base)).await
        }));
    }
    let mut rebased = 0;
    for task in tasks {
        let result = task
            .await
            .unwrap()
            .expect("disjoint regions both apply, even with a stale base");
        rebased += usize::from(result.details["rebased"] == json!(true));
    }
    // The first writer lands on its own base; the second rebases onto it.
    assert_eq!(rebased, 1);
    let content = text(&env, "note.txt").await;
    assert!(content.contains("first"), "{content}");
    assert!(content.contains("second"), "{content}");
}

#[tokio::test]
async fn concurrent_edits_to_the_same_region_report_a_conflict() {
    let (env, ctx) = fresh_context();
    seed(&env, "note.txt", SOURCE).await;
    let base = read_version(&ctx, "note.txt").await;

    let ctx = Arc::new(ctx);
    let mut tasks = Vec::new();
    for new in ["first", "second"] {
        let ctx = ctx.clone();
        let base = base.clone();
        tasks.push(tokio::spawn(async move {
            edit(&ctx, "note.txt", "one", new, Some(&base)).await
        }));
    }
    let mut wins = 0;
    let mut conflicts = 0;
    for task in tasks {
        match task.await.unwrap() {
            Ok(_) => wins += 1,
            Err(AgentError::Tool(message)) => {
                assert!(message.contains("Version conflict"), "{message}");
                conflicts += 1;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert_eq!(wins, 1);
    assert_eq!(conflicts, 1);
}

#[tokio::test]
async fn version_none_does_not_let_edit_create_a_file() {
    let (env, ctx) = fresh_context();
    let _ = env;
    let error = tool_error(edit(&ctx, "missing.txt", "one", "two", Some("none")).await);
    assert!(!error.is_empty());
    assert!(!error.contains("Version conflict"), "{error}");
}
