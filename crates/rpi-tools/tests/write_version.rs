//! Versioned writes: `read` reports a content version and `write` can require
//! it through `expectVersion`, so two writers sharing one file cannot silently
//! discard each other's work. Unversioned writes keep their old behaviour.

use std::sync::Arc;

use rpi_agent::agent_tool::AgentTool;
use rpi_agent::error::AgentError;
use rpi_tools::{
    create_read_tool, create_write_tool, ExecutionToolContext, FileSystem, InMemoryExecutionEnv,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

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

async fn write(
    ctx: &ExecutionToolContext,
    path: &str,
    content: &str,
    expect_version: Option<&str>,
) -> Result<rpi_agent::types::AgentToolResult, AgentError> {
    let mut params = json!({ "path": path, "content": content });
    if let Some(version) = expect_version {
        params["expectVersion"] = version.into();
    }
    run(create_write_tool(ctx), params).await
}

/// Version reported by `read`, exactly as a caller would learn it.
async fn read_version(ctx: &ExecutionToolContext, path: &str) -> String {
    let result = run(create_read_tool(ctx, None), json!({ "path": path }))
        .await
        .expect("read succeeds");
    let version = result.details["version"].as_str().expect("version");
    let text = match &result.content[0] {
        rpi_agent::types::TextContentOrImage::Text(text) => &text.text,
        other => panic!("text expected, got {other:?}"),
    };
    assert!(
        text.starts_with(&format!("[version: {version}]\n")),
        "read output must lead with its version, got: {text}"
    );
    version.to_string()
}

async fn file_text(env: &InMemoryExecutionEnv, path: &str) -> String {
    let abs = env.absolute_path(path, None).await.unwrap();
    env.read_text_file(&abs.to_string_lossy(), None)
        .await
        .unwrap()
}

#[tokio::test]
async fn unversioned_writes_keep_working_and_report_the_new_version() {
    let (_env, ctx) = fresh_context();
    let result = write(&ctx, "note.txt", "alpha\n", None)
        .await
        .expect("unversioned create");
    assert_eq!(
        result.details["version"].as_str().unwrap(),
        rpi_tools::content_version(b"alpha\n")
    );
    // Overwriting without a guard stays legal: existing prompts and extensions
    // must not break.
    write(&ctx, "note.txt", "beta\n", None)
        .await
        .expect("unversioned overwrite");
}

#[tokio::test]
async fn read_then_write_with_the_observed_version_succeeds() {
    let (env, ctx) = fresh_context();
    write(&ctx, "note.txt", "alpha\n", None).await.unwrap();

    let version = read_version(&ctx, "note.txt").await;
    write(&ctx, "note.txt", "beta\n", Some(&version))
        .await
        .expect("matching version writes");
    assert_eq!(file_text(&env, "note.txt").await, "beta\n");
}

#[tokio::test]
async fn a_stale_version_is_refused_and_leaves_the_file_untouched() {
    let (env, ctx) = fresh_context();
    write(&ctx, "note.txt", "alpha\n", None).await.unwrap();
    let stale = read_version(&ctx, "note.txt").await;

    // Another writer lands first.
    write(&ctx, "note.txt", "someone else\n", None)
        .await
        .unwrap();
    let current = read_version(&ctx, "note.txt").await;

    let error = write(&ctx, "note.txt", "clobber\n", Some(&stale))
        .await
        .expect_err("stale version must be refused");
    let message = match error {
        AgentError::Tool(message) => message,
        other => panic!("expected a tool error, got {other:?}"),
    };
    assert!(message.contains(&stale), "message was: {message}");
    assert!(message.contains(&current), "message was: {message}");
    assert_eq!(file_text(&env, "note.txt").await, "someone else\n");

    // Retrying with the fresh version is the documented recovery.
    write(&ctx, "note.txt", "clobber\n", Some(&current))
        .await
        .expect("fresh version writes");
    assert_eq!(file_text(&env, "note.txt").await, "clobber\n");
}

#[tokio::test]
async fn version_none_guards_file_creation() {
    let (_env, ctx) = fresh_context();
    write(&ctx, "new.txt", "first\n", Some(rpi_tools::VERSION_NONE))
        .await
        .expect("none allows creating a missing file");
    write(&ctx, "new.txt", "second\n", Some(rpi_tools::VERSION_NONE))
        .await
        .expect_err("none refuses an existing file");
    write(&ctx, "other.txt", "first\n", Some("c1:0123456789abcdef"))
        .await
        .expect_err("a content version cannot create a missing file");
}

#[tokio::test]
async fn blank_expectations_never_disable_the_guard() {
    let (env, ctx) = fresh_context();
    write(&ctx, "note.txt", "alpha\n", None).await.unwrap();
    for blank in ["", "   "] {
        write(&ctx, "note.txt", "beta\n", Some(blank))
            .await
            .expect_err("blank expectVersion must not match");
    }
    assert_eq!(file_text(&env, "note.txt").await, "alpha\n");
}

#[tokio::test]
async fn concurrent_versioned_writes_let_exactly_one_writer_win() {
    let (_env, ctx) = fresh_context();
    write(&ctx, "shared.txt", "base\n", None).await.unwrap();
    let version = read_version(&ctx, "shared.txt").await;

    // Every writer holds the same observed version, like workers that read the
    // file before any of them wrote. The per-path queue serializes them, so
    // exactly one compare-and-swap can succeed.
    let ctx = Arc::new(ctx);
    let mut tasks = Vec::new();
    for index in 0..8 {
        let ctx = ctx.clone();
        let version = version.clone();
        tasks.push(tokio::spawn(async move {
            write(
                &ctx,
                "shared.txt",
                &format!("writer {index}\n"),
                Some(&version),
            )
            .await
        }));
    }
    let mut wins = 0;
    let mut refusals = 0;
    for task in tasks {
        match task.await.unwrap() {
            Ok(_) => wins += 1,
            Err(AgentError::Tool(message)) => {
                assert!(message.contains("expectVersion"), "message was: {message}");
                refusals += 1;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert_eq!(wins, 1, "exactly one writer may win a contested version");
    assert_eq!(refusals, 7);
}

#[tokio::test]
async fn large_files_use_a_weak_version_that_write_accepts() {
    let (env, ctx) = fresh_context();
    let body = "x".repeat(70 * 1024);
    write(&ctx, "big.txt", &body, None).await.unwrap();

    let version = read_version(&ctx, "big.txt").await;
    assert!(version.starts_with("w1:"), "version was {version}");
    write(&ctx, "big.txt", &body, Some(&version))
        .await
        .expect("the weak version read accepts the write");
    assert_eq!(file_text(&env, "big.txt").await, body);
}
