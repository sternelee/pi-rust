# File versions and versioned writes

Several workers can edit one project at the same time: independent runs created
through `RuntimeActionId::IndependentRun` share the parent's tools, and therefore
the same `ExecutionEnv` and the same per-path mutation queue
(`rpi-tools/src/file_mutation_queue.rs`). The queue already stops two writes from
interleaving. What it cannot stop by itself is a **lost update**: a worker reads
a file, another worker changes it, and the first worker then overwrites the
change it never saw.

File versions close that hole with optimistic concurrency instead of locks held
across turns.

## Version format

A version identifies **bytes**, not a point in time. Identical content produces
an identical version in every session, child run and process, so versions never
need a shared counter or persistent state.

| Form | Meaning |
| --- | --- |
| `c1:<16 hex>` | Strong: SHA-256 over the whole file content. |
| `w1:<16 hex>` | Weak: file size + mtime, for files larger than 64 KiB. |
| `none` | The file does not exist. |

Strong versus weak is decided **from the file size alone**
(`version::VERSION_HASH_MAX_BYTES`, 64 KiB, the same threshold the read tool
uses to switch to its streaming preview). That is what makes the version `read`
reports always equal to the version `write` checks; a weak version never forces
a whole-file read on either side. Two same-size writes inside one millisecond
can share a weak version — that is the documented limit of the `w1:` prefix, not
a silent guarantee.

## `read` reports the version

Text results lead with one metadata line, and `details.version` carries the same
token for UI and extensions:

```text
[version: c1:9f2c41ab07de55a1]
fn parse_expr(...) { ... }
```

Large files report their weak version the same way. The remote `FileIORouter`
backend cannot hash the remote file, so that path emits no version line and no
`details.version`.

## `write` accepts `expectVersion`

```json
{"path":"src/parse.rs","content":"...","expectVersion":"c1:9f2c41ab07de55a1"}
```

The check runs **inside the per-path mutation queue**, immediately before the
write, so the comparison and the write are atomic with respect to every other
tool that mutates the same path.

- Match → the write proceeds; `details.version` reports the version of the
  content just written.
- Mismatch → nothing is written and the tool fails with both versions and the
  recovery instruction: read again, retry with the current version, or omit
  `expectVersion` to overwrite unconditionally.
- `expectVersion: "none"` requires creating the file, so two workers cannot both
  believe they created it. An empty or blank `expectVersion` never matches.
- Omitting `expectVersion` keeps the previous behaviour exactly. Existing
  prompts, tests and extensions are unaffected.
- `expectVersion` is rejected on the remote `FileIORouter` backend rather than
  silently ignored.

## `edit` accepts `expectVersion`

```json
{"path":"src/parse.rs","expectVersion":"c1:9f2c41ab07de55a1",
 "edits":[{"oldText":"...","newText":"..."}]}
```

Edits always match against the content read **inside the mutation queue**, so an
edit whose target region nobody touched already applies to a newer file. The
base version makes that explicit instead of accidental:

- Base matches the current version → the ordinary path, unchanged.
- Base is stale but every `oldText` still matches → the edit applies and the
  result is marked `details.rebased: true`, with `details.baseVersion` and
  `details.version` (the version written). The text result also says
  `Rebased onto version ...`, because the caller should review the surrounding
  changes before deriving the next edit from its old snapshot.
- Base is stale and some `oldText` no longer matches → nothing is written. The
  error leads with `Version conflict`, both versions, and the version to retry
  with. The matcher's diagnostic follows with the closest current region, and
  when the file is at most 8 KiB the error also appends the whole current
  content, so a retry needs no extra `read` round trip.
- No `expectVersion` → behaviour is exactly as before, including error text.
- As with `write`, `expectVersion` is rejected on the remote backend.

Two workers editing **different functions of one file** therefore both succeed,
the second one as a rebase. Two workers editing the **same region** get one
success and one explicit conflict, never a silent overwrite.

## `__rpi.actorId` identifies the calling run

Every independent run gets a distinct actor (`nativeDurableActor`, minted in
`rpi-harness/src/agent_harness/child.rs`). Plugin tools now receive it as
`__rpi.actorId`, on both plugin driver paths (`tool.rs` and `tool/wake.rs`):

```json
{"__rpi":{"sessionId":"shared-by-every-child","independentRun":true,"actorId":"child-<uuid>"}}
```

`sessionId` is cloned into every child and therefore cannot distinguish two
workers; `actorId` can. Coordination state that used to need a model-supplied
label — file leases, worker rosters, plan ownership — can key on it instead. The
value is host-owned: a model-supplied `actorId` is overwritten in a child run
and stripped on the main session. Native tools can read the same identity with
`rpi_agent::tool_execution_scope::execution_context()`.

## Limits

- **Advisory against uncooperative writers.** A `bash` command that rewrites a
  file bypasses the queue and the version check. The next versioned write sees a
  different version and refuses, which is the intended failure mode.
- **A version check is not a merge.** A refused write means "re-read and redo
  the change", not "the host merged two edits".
- **Weak versions are heuristic** for files above 64 KiB (see above).
- **`read` output changed**: one leading `[version: ...]` line. Code that copies
  `oldText` for `edit` is unaffected because the line is bracketed metadata, not
  file content.

## Region leases (`lease` tool)

Versions stop silent lost updates; region leases stop **semantic** collisions.
Two workers editing different functions of one file both succeed, while two
workers taking the same function collide before either writes — even when both
`oldText` anchors still match.

```json
{"path":"src/parse.rs","start":120,"end":180,"intent":"rewrite parse_expr"}
{"path":"src/parse.rs","renew":true}
{"path":"src/parse.rs","release":true}
{"list":true}
```

- A lease is a 1-based inclusive **line range** on one canonical path, owned by
the caller's host actor (`nativeDurableActor` for an independent run, `main` for
the top-level session). The model never supplies the actor, so a worker cannot
claim or release a sibling's region by naming it.
- The registry is process-global, so independent runs and sessions in one host
process coordinate without IPC. Leases expire after 10 minutes and only their
owner can renew or release them.
- **Enforcement is in the native tools**, inside the same per-path mutation
  queue as the write:
  - `edit` computes the old-file line span it changes (from the diff between the
    bytes it read and the bytes it will write). If that span intersects another
    actor's lease, the edit is refused with the holder, range and intent, and
    nothing is written. A successful edit shifts every later lease by the line
    delta it introduced, so later checks compare against real current lines.
  - `write` replaces the whole file, so it is refused whenever any other actor
    holds a lease on the path. Use `edit` outside the held range, or wait for
    release/expiry.
- Claim conflicts are returned as a normal result (`details.granted: false`,
`details.conflict`), not an error: pick another region instead of retrying.
- `lease` is registered as a default built-in tool, so independent runs inherit
it with the rest of the tool list.

Limits: a shell command still bypasses both leases and versions; a tool that
shadows the built-in `edit`/`write` (an extension) is not enforced unless it
implements the same checks; and the top-level session is one actor per process,
so two separate top-level sessions only exclude each other through their own
coordination.

Measured on the real host, so the wording matches what actually happens:

- **Out-of-band edits do not shift leases.** Leasing lines 6-9 and then inserting
  a line at line 1 with `bash` leaves the lease at 6-9 while the region moved to
  7-10. Ranges therefore drift by the out-of-band delta until the lease expires
  or is re-acquired. The version check is the safety net there: the next
  versioned write is refused (or rebased), so content cannot be lost silently.
- **Your own lease never blocks you.** Enforcement compares actors, so a session
  that holds a range keeps editing it; bash writes from that same session are
  likewise accepted. Leases exclude *other* actors, not yourself.

### Two host rules the first real run proved

1. **Path keys must be canonical.** The native tools key the table by the
environment's absolute path (`/private/tmp/…` for `/tmp` on macOS). A plugin that
passes a relative path must also pass `cwd`, and the handler canonicalizes; without
that, the two sides write different keys and enforcement silently stops working.
2. **Dispatch runs off the tool task.** A runtime action is handled on its own
task, where the tool's task-local execution scope no longer exists. The actor is
therefore captured when the invocation is created and stamped into the action
arguments (overwriting anything the plugin supplied); reading
`execution_context()` inside the handler would label every worker `main`.

## Plugin access: `RuntimeActionId::FileLease` (35)

Extensions reach the same table without naming an actor (the host derives it):

```json
{"op":"acquire","paths":["src/parse.rs#120-180"],"intent":"rewrite parse_expr"}
{"op":"release","paths":["src/parse.rs#120-180"]}
{"op":"renew","paths":["src/parse.rs#120-180"]}
{"op":"list","path":"src/parse.rs"}
```

- Range specs are `path#start-end` (1-based inclusive); `path#` is the whole
file. `cwd` is optional and resolves relative paths. `path#fn:symbol` is not
resolved by the host — an extension that wants symbol ranges resolves them
to concrete lines itself.
- `acquire` is all-or-nothing: it answers `{"granted":false,"conflict":…}`
and grants nothing on a collision, including a race between the pre-check and
the grant (which it rolls back).
- `release`/`renew` affect only the calling actor's leases. A ranged release
drops the overlap; a whole-file release drops everything the actor holds on the
path.

`rpi-swarm`'s `swarm_claim` accepts the same `path#start-end` suffix and forwards
ranged claims here, so the swarm's lane reservations and the native tools'
enforcement agree.

## Next increments

- Optional three-way merge against the base snapshot the caller read.
