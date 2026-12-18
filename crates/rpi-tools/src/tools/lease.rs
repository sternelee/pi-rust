//! Built-in `lease` tool: reserve a line range of one file while editing it.
//!
//! The `edit` and `write` tools enforce these leases: an edit touching lines
//! another actor holds is refused before it writes, and a whole-file write over
//! any other actor's lease is refused too. The actor comes from the host
//! execution scope, so a worker cannot claim or release a sibling's region by
//! naming it.

use std::sync::Arc;

use async_trait::async_trait;
use rpi_agent::agent_tool::AgentTool;
use rpi_agent::error::AgentError;
use rpi_agent::types::{AgentToolResult, TextContentOrImage, ToolResultPartial};
use rpi_ai::types::{ConstrainedSamplingConfig, ConstrainedStrictness, Tool};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;

use crate::env::ExecutionEnv;
use crate::path_utils::resolve_tool_path;
use crate::region_leases::{current_actor, global as region_leases, LEASE_TTL_MS};
use crate::tools::tool_context::ExecutionToolContext;

#[derive(Debug, Clone, JsonSchema, Deserialize)]
pub struct LeaseInput {
    /// File to lease (relative or absolute). Required unless `list` is true.
    #[serde(default)]
    pub path: Option<String>,
    /// First leased line, 1-based inclusive.
    #[serde(default)]
    pub start: Option<u32>,
    /// Last leased line, 1-based inclusive.
    #[serde(default)]
    pub end: Option<u32>,
    /// Short note shown to other workers that collide with this lease.
    #[serde(default)]
    pub intent: Option<String>,
    /// Release this actor's leases on `path` (optionally only the given range).
    #[serde(default)]
    pub release: bool,
    /// Refresh the expiry of this actor's leases on `path`.
    #[serde(default)]
    pub renew: bool,
    /// List active leases (optionally filtered by `path`), without claiming.
    #[serde(default)]
    pub list: bool,
}

/// The built-in `lease` tool.
pub struct LeaseTool {
    schema: Tool,
    env: Arc<dyn ExecutionEnv>,
}

fn schema() -> Tool {
    let params = schemars::schema_for!(LeaseInput);
    Tool {
        name: "lease".to_string(),
        description: "Reserve a line range of one file while editing it, so another worker cannot change the same region concurrently. Call it before editing a shared file, right after `read` shows you the lines: {\"path\":\"src/parse.rs\",\"start\":120,\"end\":180,\"intent\":\"rewrite parse_expr\"}. The edit tool refuses to touch lines another actor holds and shifts other actors' ranges after your edit; write refuses to overwrite a file another actor holds. Different regions of one file may be leased at the same time. Leases expire after 10 minutes, so pass renew:true while still working and release:true when done. The actor is assigned by the host; a worker cannot claim or release for another."
            .to_string(),
        parameters: rpi_ai::types::Schema::new(serde_json::to_value(params).unwrap_or_default()),
        constrained_sampling: Some(ConstrainedSamplingConfig::JsonSchema {
            strict: ConstrainedStrictness::Prefer,
        }),
    }
}

/// Build the `lease` tool from a context.
pub fn create_lease_tool(context: &ExecutionToolContext) -> Arc<dyn AgentTool> {
    Arc::new(LeaseTool {
        schema: schema(),
        env: context.env().clone(),
    })
}

fn text_result(message: String, details: serde_json::Value) -> AgentToolResult {
    AgentToolResult {
        content: vec![TextContentOrImage::text(message)],
        details,
        ..Default::default()
    }
}

async fn resolve_path(
    env: &dyn ExecutionEnv,
    path: &str,
    signal: &CancellationToken,
) -> Result<String, AgentError> {
    resolve_tool_path(env, path, Some(signal))
        .await
        .map_err(|error| AgentError::Tool(error.to_string()))
}

#[async_trait]
impl AgentTool for LeaseTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "lease"
    }

    async fn execute(
        &self,
        _tool_call_id: &str,
        params: serde_json::Value,
        signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let input: LeaseInput = serde_json::from_value(params)
            .map_err(|error| AgentError::Validation(format!("lease input invalid: {error}")))?;
        if signal.is_cancelled() {
            return Err(AgentError::Tool("lease cancelled".into()));
        }
        let actor = current_actor();
        let leases = region_leases();

        // `list` is read-only and may omit `path`.
        if input.list {
            let path = match input.path.as_deref() {
                Some(path) if !path.trim().is_empty() => {
                    Some(resolve_path(self.env.as_ref(), path, &signal).await?)
                }
                _ => None,
            };
            let active = leases.list(path.as_deref());
            let message = if active.is_empty() {
                "No active leases.".to_string()
            } else {
                let mut out = format!("Active leases ({}):", active.len());
                for lease in &active {
                    let intent = lease
                        .intent
                        .as_deref()
                        .map(|intent| format!(" — {intent}"))
                        .unwrap_or_default();
                    out.push_str(&format!(
                        "\n  {} lines {}-{} held by {}{intent}",
                        lease.path, lease.start, lease.end, lease.actor
                    ));
                }
                out
            };
            return Ok(text_result(
                message,
                serde_json::json!({ "op": "list", "actor": actor, "leases": active }),
            ));
        }

        let raw_path = input
            .path
            .as_deref()
            .filter(|path| !path.trim().is_empty())
            .ok_or_else(|| AgentError::Tool("lease requires `path`".into()))?;
        let path = resolve_path(self.env.as_ref(), raw_path, &signal).await?;

        if input.release {
            let range = match (input.start, input.end) {
                (Some(start), Some(end)) => {
                    let range = validate_range(start, end)?;
                    Some(range)
                }
                (None, None) => None,
                _ => {
                    return Err(AgentError::Tool(
                        "release accepts `start` and `end` together, or neither to release the whole path"
                            .into(),
                    ))
                }
            };
            let released = leases.release(&actor, &path, range);
            return Ok(text_result(
                format!("Released {released} lease(s) for {actor} on {path}."),
                serde_json::json!({ "op": "release", "actor": actor, "path": path, "released": released }),
            ));
        }

        if input.renew {
            let renewed = leases.renew(&actor, &path);
            return Ok(text_result(
                format!("Renewed {renewed} lease(s) for {actor} on {path}."),
                serde_json::json!({ "op": "renew", "actor": actor, "path": path, "renewed": renewed }),
            ));
        }

        let start = input
            .start
            .ok_or_else(|| AgentError::Tool("lease requires `start` (1-based line)".into()))?;
        let end = input
            .end
            .ok_or_else(|| AgentError::Tool("lease requires `end` (1-based line)".into()))?;
        let (start, end) = validate_range(start, end)?;
        let intent = input
            .intent
            .as_deref()
            .map(str::trim)
            .filter(|intent| !intent.is_empty());
        match leases.acquire(&actor, &path, start, end, intent) {
            Ok(lease) => Ok(text_result(
                format!(
                    "Lease granted to {actor} for {path} lines {start}-{end}. Other actors editing these lines will be refused until you release it or it expires ({} minutes).",
                    LEASE_TTL_MS / 60_000
                ),
                serde_json::json!({
                    "op": "acquire",
                    "granted": true,
                    "actor": actor,
                    "path": path,
                    "start": start,
                    "end": end,
                    "lease": lease,
                }),
            )),
            Err(conflict) => Ok(text_result(
                format!(
                    "Lease conflict for {path} lines {start}-{end}: {}. Do not edit inside the held range: choose another region, or wait until the holder releases it or the lease expires. Editing outside the held range is fine.",
                    conflict.describe(&path)
                ),
                serde_json::json!({
                    "op": "acquire",
                    "granted": false,
                    "actor": actor,
                    "path": path,
                    "start": start,
                    "end": end,
                    "conflict": conflict,
                }),
            )),
        }
    }
}

fn validate_range(start: u32, end: u32) -> Result<(usize, usize), AgentError> {
    let start = start as usize;
    let end = end as usize;
    if start == 0 {
        return Err(AgentError::Tool(
            "`start` is 1-based and must be >= 1".into(),
        ));
    }
    if end < start {
        return Err(AgentError::Tool(format!(
            "`end` ({end}) must be >= `start` ({start})"
        )));
    }
    Ok((start, end))
}
