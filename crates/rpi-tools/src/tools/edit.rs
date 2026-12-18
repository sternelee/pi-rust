//! Mirrors `packages/agent/src/harness/tools/edit.ts` — the built-in `edit`
//! `AgentTool`. Performs exact-text replacements (with fuzzy fallback) on a
//! single file, serialized per canonical path via the file-mutation-queue.
//!
//! `prepare_arguments` folds legacy top-level `oldText`/`newText` into the
//! `edits[]` array and parses a JSON-string `edits`, mirroring
//! `prepareEditArguments`. The execute path runs:
//! `fileInfo` → `readTextFile` → `stripBom` → match in normalized views →
//! splice original spans → restore the BOM → `writeFile`,
//! with `generateDiffString` + `generateUnifiedPatch` in the
//! details.

use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::FutureExt;
use rpi_agent::agent_tool::AgentTool;
use rpi_agent::error::AgentError;
use rpi_agent::types::{AgentToolResult, TextContentOrImage, ToolResultPartial};
use rpi_ai::types::{ConstrainedSamplingConfig, ConstrainedStrictness, Tool};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;

use crate::env::{check_cancel_file, FileContent};
use crate::error::{FileError, FileErrorCode};
use crate::file_io::{
    resolve_client_path, with_tool_mutation_queue, FileIOOperation, FileIOReadRange, FileIORouter,
};
use crate::file_mutation_queue::MutatingEnv;
use crate::path_utils::resolve_tool_path;
use crate::tools::edit_diff::{
    apply_edits_with_cancel, changed_old_span, diff_skipped, mutation_diff_details, strip_bom,
    ReplaceEdit, MAX_DIFF_INPUT_BYTES,
};
use crate::tools::tool_context::ExecutionToolContext;
use crate::version::{content_version, current_version, version_matches};

// Input for the edit tool. Mirrors TS `EditToolInput`.
#[derive(Debug, Clone, JsonSchema, Deserialize)]
pub struct EditInput {
    /// Path to the file to edit (relative or absolute).
    pub path: String,
    /// One or more targeted replacements.
    pub edits: Vec<ReplaceEditJson>,
    /// Optional base version: the `[version: ...]` token from `read`. When the
    /// file has moved on, the edit still applies if every oldText matches the
    /// current content (a rebase); otherwise it fails with the current version
    /// and the current text to rebuild the edit from.
    #[serde(default, rename = "expectVersion")]
    pub expect_version: Option<String>,
}

// JSON-schema-facing edit shape (camelCase to match the TS wire contract).
#[derive(Debug, Clone, JsonSchema, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplaceEditJson {
    /// Exact text for one targeted replacement. Must be unique in the original
    /// file and must not overlap with any other edit's `oldText` in the same call.
    pub old_text: String,
    /// Replacement text for this targeted edit.
    pub new_text: String,
}

/// Structured details for the edit tool. Mirrors TS `EditToolDetails`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EditToolDetails {
    pub diff: String,
    pub patch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_changed_line: Option<usize>,
}

/// What a versioned edit produced, beyond the optional diff preview.
struct EditOutcome {
    preview: Option<(String, String)>,
    /// Version of the content just written.
    version: String,
    /// `(base, current)` when the caller's base version was stale and the edit
    /// applied to newer content anyway.
    rebased: Option<(String, String)>,
}

/// Largest current-file excerpt appended to a stale-base conflict. Bigger
/// files keep the matcher's bounded candidate hints instead.
const MAX_CONFLICT_EXCERPT_BYTES: usize = 8 * 1024;

/// The built-in `edit` tool.
pub struct EditTool {
    schema: Tool,
    env: Arc<dyn MutatingEnv>,
    file_io: Option<Arc<FileIORouter>>,
}

impl EditTool {
    fn schema() -> Tool {
        let params = schemars::schema_for!(EditInput);
        Tool {
            name: "edit".to_string(),
            description: "Edit a single file using exact text replacement. Before editing, use read to inspect the current target region and copy oldText from that output, preserving whitespace and excluding display line numbers or truncation markers. If matching fails, read the target region again and rebuild the edit from the current content before retrying. Every edits[].oldText must match a unique, non-overlapping region of the original file. Each edit is matched against the same original file snapshot, not incrementally after earlier edits. Do not include overlapping or nested edits. If two changes affect the same block or nearby lines, merge them into one edit. Choose enough surrounding lines from the read output to make each oldText occur exactly once in the entire file; do not use a repeated statement or short identifier alone. If multiple matches are reported, use their line numbers and context to expand oldText for the intended location before retrying. Use camelCase oldText/newText fields. Optional expectVersion (the [version: ...] token from read) records the base you edited from: when the file changed underneath you, the edit still applies if every oldText matches the current content (reported as rebased), and otherwise fails with the current version and the current text to rebuild from.".to_string(),
            parameters: rpi_ai::types::Schema::new(
                serde_json::to_value(params).unwrap_or_default(),
            ),
            constrained_sampling: Some(ConstrainedSamplingConfig::JsonSchema {
                strict: ConstrainedStrictness::Prefer,
            }),
        }
    }
}

/// Build the `edit` tool from a context. Requires a mutation-capable env.
/// Mirrors TS `createEditTool`.
pub fn create_edit_tool(context: &ExecutionToolContext) -> Arc<dyn AgentTool> {
    let env = context
        .mutating_env()
        .expect("edit tool requires a mutation-capable ExecutionToolContext")
        .clone();
    Arc::new(EditTool {
        schema: EditTool::schema(),
        env,
        file_io: context.file_io().cloned(),
    })
}

#[async_trait]
impl AgentTool for EditTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "edit"
    }

    /// Fold legacy `oldText`/`newText` and parse a JSON-string `edits`. Mirrors
    /// `prepareEditArguments`.
    fn prepare_arguments(&self, args: serde_json::Value) -> Result<serde_json::Value, AgentError> {
        Ok(prepare_edit_arguments(args))
    }

    async fn execute(
        &self,
        _tool_call_id: &str,
        params: serde_json::Value,
        signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let input: EditInput = serde_json::from_value(params)
            .map_err(|e| AgentError::Validation(format!("edit input invalid: {e}")))?;
        // Validate edits non-empty.
        if input.edits.is_empty() {
            return Err(AgentError::Tool(
                "Edit tool input is invalid. edits must contain at least one replacement.".into(),
            ));
        }
        let expect_version = input.expect_version;
        let expect_for_details = expect_version.clone();
        let edits: Vec<ReplaceEdit> = input
            .edits
            .into_iter()
            .map(|e| ReplaceEdit {
                old_text: e.old_text,
                new_text: e.new_text,
            })
            .collect();
        let path = input.path.clone();
        let path_for_msg = path.clone();
        let edits_count = edits.len();

        let client = match &self.file_io {
            Some(router) => router
                .select(FileIOOperation::Edit)
                .await
                .map_err(|e| file_err_to_agent(e.into()))?,
            None => None,
        };
        let abs = if client.is_some() {
            resolve_client_path(self.env.as_env().cwd(), &path)
                .map_err(|e| file_err_to_agent(e.into()))?
        } else {
            resolve_tool_path(self.env.as_env(), &path, Some(&signal))
                .await
                .map_err(file_err_to_agent)?
        };
        let abs_str = abs;
        let client_selected = client.is_some();
        if client_selected && expect_version.is_some() {
            return Err(AgentError::Tool(
                "expectVersion is not supported by the configured remote file backend; omit it or use the local backend."
                    .into(),
            ));
        }

        let env = self.env.clone();
        let env_ref = env.clone();
        let abs_for_closure = abs_str.clone();
        let preview = with_tool_mutation_queue(
            if client_selected {
                self.file_io.as_deref()
            } else {
                None
            },
            &*env_ref,
            &abs_str,
            &signal,
            move |cancel: &CancellationToken| -> BoxFuture<'_, Result<EditOutcome, FileError>> {
                let abs_str = abs_for_closure;
                async move {
                    check_abort(cancel)?;
                    // The version is resolved inside the queue, against the same
                    // bytes the edit will match, so the check and the write are
                    // atomic with respect to every other writer of this path.
                    let observed = match expect_version.as_deref() {
                        Some(_) => Some(current_version(env.as_env(), &abs_str, Some(cancel)).await?),
                        None => None,
                    };
                    let stale = match (expect_version.as_deref(), observed.as_deref()) {
                        (Some(expected), Some(observed)) => !version_matches(expected, observed),
                        _ => false,
                    };
                    let read = if let Some(client) = &client {
                        client
                            .read_text(&abs_str, FileIOReadRange::Complete, cancel)
                            .await
                            .map_err(FileError::from)?
                    } else {
                        // Local authority retains its original FileInfo check.
                        let info = env.as_env().file_info(&abs_str, Some(cancel)).await?;
                        if !matches!(
                            info.kind,
                            crate::env::FileKind::File | crate::env::FileKind::Symlink
                        ) {
                            return Err(FileError::new(
                                FileErrorCode::Invalid,
                                format!("Could not edit file: {path}. Path is not a file."),
                            ));
                        }
                        env.as_env().read_text_file(&abs_str, Some(cancel)).await?
                    };
                    let path_for_error = path.clone();
                    let path_for_lease = path_for_error.clone();
                    // Kept only for a stale-base conflict: the caller then gets
                    // the current text in the same round trip instead of having
                    // to read the file again before rebuilding its edit.
                    let current_text = stale.then(|| read.clone());
                    let (original, final_content) = prepare_replacement(read, edits, path, cancel)
                        .await
                        .map_err(|error| {
                            if !stale {
                                return error;
                            }
                            let expected = expect_version.as_deref().unwrap_or_default();
                            let observed = observed.as_deref().unwrap_or_default();
                            // The matcher already reports the closest current
                            // region verbatim; add why it moved and how to retry.
                            let mut message = format!(
                                "Version conflict in {path_for_error}: expectVersion {expected} is stale, the current version is {observed} (another writer changed this file). Rebuild oldText from the current text below and retry with expectVersion {observed}.\n{error}"
                            );
                            if let Some(current) = current_text
                                .as_deref()
                                .filter(|text| text.len() <= MAX_CONFLICT_EXCERPT_BYTES)
                            {
                                message.push_str(&format!(
                                    "\n\nCurrent content of {path_for_error} (version {observed}):\n{current}"
                                ));
                            }
                            FileError::new(error.code, message).with_path(path_for_error)
                        })?;
                    check_abort(cancel)?;
                    // Region leases: a change touching lines another actor holds
                    // is refused inside the same per-path critical section as
                    // the write, so the check cannot race a competing edit.
                    let leases = crate::region_leases::global();
                    let actor = crate::region_leases::current_actor();
                    let changed = changed_old_span(&original, &final_content);
                    if let Some((start, end, _)) = changed {
                        if let Err(conflict) = leases.check(&actor, &abs_str, start, end) {
                            return Err(FileError::new(
                                FileErrorCode::Invalid,
                                format!(
                                    "Lease conflict in {path_for_lease}: this edit changes lines {start}-{end}, but {}. Edit outside the held range, or wait until the holder releases it or the lease expires.",
                                    conflict.describe(&path_for_lease)
                                ),
                            )
                            .with_path(path_for_lease.clone()));
                        }
                    }
                    let preview = (original.len().saturating_add(final_content.len())
                        <= MAX_DIFF_INPUT_BYTES)
                        .then(|| (original, final_content.clone()));
                    let version = content_version(final_content.as_bytes());
                    if let Some(client) = &client {
                        client
                            .write_text(&abs_str, final_content, cancel)
                            .await
                            .map_err(FileError::from)?;
                    } else {
                        env.as_env()
                            .write_file(&abs_str, FileContent::Text(final_content), Some(cancel))
                            .await?;
                    }
                    if let Some((start, end, delta)) = changed {
                        leases.shift_after_edit(&actor, &abs_str, start, end, delta);
                    }
                    let rebased = stale.then(|| {
                        (
                            expect_version.clone().unwrap_or_default(),
                            observed.clone().unwrap_or_default(),
                        )
                    });
                    Ok(EditOutcome {
                        preview,
                        version,
                        rebased,
                    })
                }
                .boxed()
            },
        )
        .await;

        let outcome = preview.map_err(file_err_to_agent)?;
        let preview = outcome.preview;
        let mut message =
            format!("Successfully replaced {edits_count} block(s) in {path_for_msg}.");
        if let Some((base, current)) = &outcome.rebased {
            message.push_str(&format!(
                " Rebased onto version {current}: the file changed since your base {base}, but every oldText still matched the current content. Review the surrounding changes before editing again."
            ));
        }
        let mut details = if signal.is_cancelled() {
            diff_skipped("cancelled")
        } else if let Some((original, written)) = preview {
            mutation_diff_details(path_for_msg, original, written, &signal).await
        } else {
            diff_skipped("content_too_large")
        };
        if let Some(details) = details.as_object_mut() {
            if details
                .get("first_changed_line")
                .is_some_and(serde_json::Value::is_null)
            {
                details.remove("first_changed_line");
            }
        }

        if !details.is_object() {
            details = serde_json::json!({});
        }
        details["version"] = serde_json::json!(outcome.version);
        if let Some(expected) = expect_for_details {
            details["baseVersion"] = serde_json::json!(expected);
        }
        if outcome.rebased.is_some() {
            details["rebased"] = serde_json::json!(true);
        }

        Ok(AgentToolResult {
            content: vec![TextContentOrImage::text(message)],
            details,
            ..Default::default()
        })
    }
}

/// Compute the replacement while the path remains locked. The worker owns
/// only text, so cancellation can release the queue before computation stops.
async fn prepare_replacement(
    read: String,
    edits: Vec<ReplaceEdit>,
    path: String,
    cancel: &CancellationToken,
) -> Result<(String, String), FileError> {
    check_cancel_file(Some(cancel), Some(&path))?;
    let worker_cancel = cancel.clone();
    let worker_path = path.clone();
    let mut worker = tokio::task::spawn_blocking(move || {
        check_cancel_file(Some(&worker_cancel), Some(&worker_path))?;
        let bom_res = strip_bom(&read);
        let (mut final_content, _) =
            apply_edits_with_cancel(bom_res.text, &edits, &worker_path, Some(&worker_cancel))?;
        if !bom_res.bom.is_empty() {
            final_content.insert_str(0, bom_res.bom);
        }
        Ok((read, final_content))
    });
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            worker.abort();
            Err(FileError::aborted().with_path(path))
        }
        result = &mut worker => result.map_err(|error| {
            FileError::new(FileErrorCode::Unknown, "edit preparation task failed")
                .with_path(path)
                .with_source(Box::new(error))
        })?,
    }
}

/// Mirrors `prepareEditArguments`: if `edits` is a JSON string, parse it into an
/// array; if legacy `oldText`/`newText` are present, append them to `edits` and
/// strip them. Returns the (possibly rewritten) args value.
fn prepare_edit_arguments(input: serde_json::Value) -> serde_json::Value {
    let mut args = match input {
        serde_json::Value::Object(m) => m,
        other => return other,
    };
    // Parse a JSON-string `edits`. Native Pi accepts either an array or one
    // edit object here; normalize both forms before serde validation.
    if let Some(edits_val) = args.get("edits").cloned() {
        match edits_val {
            serde_json::Value::String(s) => {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&s) {
                    if parsed.is_array() {
                        args.insert("edits".to_string(), parsed);
                    } else if is_single_edit_object(&parsed) {
                        args.insert("edits".to_string(), serde_json::Value::Array(vec![parsed]));
                    }
                }
            }
            value if is_single_edit_object(&value) => {
                args.insert("edits".to_string(), serde_json::Value::Array(vec![value]));
            }
            _ => {}
        }
    }
    fn is_single_edit_object(value: &serde_json::Value) -> bool {
        value
            .as_object()
            .map(|object| {
                matches!(object.get("oldText"), Some(serde_json::Value::String(_)))
                    && matches!(object.get("newText"), Some(serde_json::Value::String(_)))
            })
            .unwrap_or(false)
    }

    // Legacy oldText/newText.
    let has_legacy = matches!(args.get("oldText"), Some(serde_json::Value::String(_)))
        && matches!(args.get("newText"), Some(serde_json::Value::String(_)));
    if !has_legacy {
        return serde_json::Value::Object(args);
    }
    let old_text = args
        .get("oldText")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let new_text = args
        .get("newText")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut edits_arr = match args.get("edits").cloned() {
        Some(serde_json::Value::Array(a)) => a,
        _ => Vec::new(),
    };
    edits_arr.push(serde_json::json!({ "oldText": old_text, "newText": new_text }));
    args.remove("oldText");
    args.remove("newText");
    args.insert("edits".to_string(), serde_json::Value::Array(edits_arr));
    serde_json::Value::Object(args)
}

fn check_abort(cancel: &CancellationToken) -> Result<(), FileError> {
    if cancel.is_cancelled() {
        return Err(FileError::new(FileErrorCode::Aborted, "Operation aborted"));
    }
    Ok(())
}

fn file_err_to_agent(e: FileError) -> AgentError {
    AgentError::Tool(e.to_string())
}
