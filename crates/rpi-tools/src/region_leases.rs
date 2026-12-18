//! Advisory line-range leases for concurrent editing of one file.
//!
//! File versions (`crate::version`) stop a writer from silently discarding
//! another writer's bytes. Region leases add the missing semantic guard: two
//! workers editing **different functions** of one file should both proceed,
//! while two workers editing the **same function** should collide before either
//! writes, even when their `oldText` anchors happen to still match.
//!
//! - A lease names a canonical file path and a 1-based inclusive line range,
//!   owned by the host-derived actor of the caller ([`current_actor`]).
//! - The registry is process-global: independent runs and sessions inside one
//!   host process coordinate through the same table, with no IPC.
//! - The native `edit` tool refuses to change lines another actor holds and
//!   shifts other actors' ranges after a successful edit. `write` refuses to
//!   overwrite a file another actor holds.
//! - Leases are advisory (a shell command bypasses them), expire after
//!   [`LEASE_TTL_MS`], and are released by their own actor only.
//!
//! The built-in `lease` tool is the model-facing side of this table.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

use serde::Serialize;

/// How long a lease stays valid without being renewed.
pub const LEASE_TTL_MS: u64 = 10 * 60 * 1000;

/// One held region of a file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RegionLease {
    pub actor: String,
    pub path: String,
    pub start: usize,
    pub end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    pub expires_ms: u64,
}

/// Why a claim or edit was refused: another actor already holds an
/// intersecting range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LeaseConflict {
    pub holder: String,
    pub start: usize,
    pub end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
}

impl LeaseConflict {
    /// One-line description used in tool errors and results.
    pub fn describe(&self, path: &str) -> String {
        let intent = self
            .intent
            .as_deref()
            .map(|intent| format!(" (intent: {intent})"))
            .unwrap_or_default();
        format!(
            "lines {}-{} of {path} are held by {}{intent}",
            self.start, self.end, self.holder
        )
    }
}

/// The process-wide lease table.
pub struct RegionLeaseRegistry {
    leases: Mutex<BTreeMap<String, Vec<RegionLease>>>,
    /// Test seam: `0` uses the wall clock, any other value is "now".
    now_override: AtomicU64,
}

impl Default for RegionLeaseRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl RegionLeaseRegistry {
    pub fn new() -> Self {
        Self {
            leases: Mutex::new(BTreeMap::new()),
            now_override: AtomicU64::new(0),
        }
    }

    fn entries(&self) -> MutexGuard<'_, BTreeMap<String, Vec<RegionLease>>> {
        self.leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn now(&self) -> u64 {
        let override_now = self.now_override.load(Ordering::Relaxed);
        if override_now != 0 {
            override_now
        } else {
            now_ms()
        }
    }

    /// Test seam: pin the clock used for expiry checks (`0` restores wall time).
    pub fn set_now(&self, now_ms: u64) {
        self.now_override.store(now_ms, Ordering::Relaxed);
    }

    /// Drop expired leases. Runs before every operation so a dead holder never
    /// blocks a live one.
    fn expire(&self, entries: &mut BTreeMap<String, Vec<RegionLease>>, now: u64) {
        entries.retain(|_, leases| {
            leases.retain(|lease| lease.expires_ms > now);
            !leases.is_empty()
        });
    }

    /// Acquire `[start, end]` (1-based inclusive) for `actor`.
    ///
    /// A claim intersecting **any other actor's** lease is refused with the
    /// first conflicting holder. Re-claiming a range this actor already holds
    /// refreshes and replaces its overlapping leases.
    pub fn acquire(
        &self,
        actor: &str,
        path: &str,
        start: usize,
        end: usize,
        intent: Option<&str>,
    ) -> Result<RegionLease, LeaseConflict> {
        let now = self.now();
        let mut entries = self.entries();
        self.expire(&mut entries, now);
        let leases = entries.entry(path.to_string()).or_default();
        if let Some(conflict) = leases
            .iter()
            .filter(|lease| lease.actor != actor)
            .find(|lease| overlaps(lease.start, lease.end, start, end))
        {
            return Err(LeaseConflict {
                holder: conflict.actor.clone(),
                start: conflict.start,
                end: conflict.end,
                intent: conflict.intent.clone(),
            });
        }
        leases
            .retain(|lease| lease.actor != actor || !overlaps(lease.start, lease.end, start, end));
        let lease = RegionLease {
            actor: actor.to_string(),
            path: path.to_string(),
            start,
            end,
            intent: intent.map(str::to_string),
            expires_ms: now + LEASE_TTL_MS,
        };
        leases.push(lease.clone());
        Ok(lease)
    }

    /// Release this actor's leases on `path`. With a range, only overlaps are
    /// released; without one, every lease the actor holds on the path goes.
    /// Returns how many were released.
    pub fn release(&self, actor: &str, path: &str, range: Option<(usize, usize)>) -> usize {
        let now = self.now();
        let mut entries = self.entries();
        self.expire(&mut entries, now);
        let Some(leases) = entries.get_mut(path) else {
            return 0;
        };
        let before = leases.len();
        leases.retain(|lease| {
            if lease.actor != actor {
                return true;
            }
            match range {
                Some((start, end)) => !overlaps(lease.start, lease.end, start, end),
                None => false,
            }
        });
        let released = before - leases.len();
        if leases.is_empty() {
            entries.remove(path);
        }
        released
    }

    /// Refresh the expiry of every lease this actor holds on `path`.
    pub fn renew(&self, actor: &str, path: &str) -> usize {
        let now = self.now();
        let mut entries = self.entries();
        self.expire(&mut entries, now);
        let Some(leases) = entries.get_mut(path) else {
            return 0;
        };
        let mut renewed = 0;
        for lease in leases.iter_mut().filter(|lease| lease.actor == actor) {
            lease.expires_ms = now + LEASE_TTL_MS;
            renewed += 1;
        }
        renewed
    }

    /// Refuse when another actor holds a lease intersecting `[start, end]`.
    pub fn check(
        &self,
        actor: &str,
        path: &str,
        start: usize,
        end: usize,
    ) -> Result<(), LeaseConflict> {
        let now = self.now();
        let mut entries = self.entries();
        self.expire(&mut entries, now);
        let Some(leases) = entries.get(path) else {
            return Ok(());
        };
        match leases
            .iter()
            .filter(|lease| lease.actor != actor)
            .find(|lease| overlaps(lease.start, lease.end, start, end))
        {
            Some(conflict) => Err(LeaseConflict {
                holder: conflict.actor.clone(),
                start: conflict.start,
                end: conflict.end,
                intent: conflict.intent.clone(),
            }),
            None => Ok(()),
        }
    }

    /// Refuse when any other actor holds a lease anywhere on `path`.
    pub fn check_any(&self, actor: &str, path: &str) -> Result<(), LeaseConflict> {
        let now = self.now();
        let mut entries = self.entries();
        self.expire(&mut entries, now);
        let Some(leases) = entries.get(path) else {
            return Ok(());
        };
        match leases.iter().find(|lease| lease.actor != actor) {
            Some(conflict) => Err(LeaseConflict {
                holder: conflict.actor.clone(),
                start: conflict.start,
                end: conflict.end,
                intent: conflict.intent.clone(),
            }),
            None => Ok(()),
        }
    }

    /// Shift leases after `editor` changed old lines `[old_start, old_end]` by
    /// `line_delta` lines.
    ///
    /// Other actors' leases never overlap the edited span (that was refused by
    /// [`check`](Self::check)), so they are wholly before or after it and only
    /// need the offset. The editor's **own** leases are shifted too: holding lines
    /// 6-9 and inserting a line at line 1 means the region it cares about is now
    /// 7-10, and an unshifted lease would cover the wrong lines. An own lease that
    /// contains the edit grows by `line_delta` instead.
    pub fn shift_after_edit(
        &self,
        editor: &str,
        path: &str,
        old_start: usize,
        old_end: usize,
        line_delta: isize,
    ) {
        if line_delta == 0 {
            return;
        }
        let mut entries = self.entries();
        let Some(leases) = entries.get_mut(path) else {
            return;
        };
        for lease in leases.iter_mut() {
            if lease.start > old_end {
                let start = lease.start as isize + line_delta;
                let end = lease.end as isize + line_delta;
                lease.start = start.max(1) as usize;
                lease.end = end.max(lease.start as isize) as usize;
            } else if lease.end >= old_start {
                // The edit is inside (or at the end of) this range. Only its own
                // holder can be here: an overlapping other-actor lease was
                // refused. Grow or shrink the end to follow the content.
                let end = lease.end as isize + line_delta;
                lease.end = (end.max(lease.start as isize)).max(1) as usize;
            }
        }
        leases.retain(|lease| lease.start >= 1 && lease.end >= lease.start);
        if leases.is_empty() {
            entries.remove(path);
        }
        let _ = editor;
    }

    /// Active leases, optionally restricted to one path.
    pub fn list(&self, path: Option<&str>) -> Vec<RegionLease> {
        let now = self.now();
        let mut entries = self.entries();
        self.expire(&mut entries, now);
        let mut leases: Vec<RegionLease> = match path {
            Some(path) => entries.get(path).cloned().unwrap_or_default(),
            None => entries.values().flatten().cloned().collect(),
        };
        leases.sort_by(|a, b| (&a.path, a.start, &a.actor).cmp(&(&b.path, b.start, &b.actor)));
        leases
    }

    /// Drop every lease (tests and `/reload`-style resets).
    pub fn clear(&self) {
        self.entries().clear();
    }
}

/// 1-based inclusive ranges intersect.
fn overlaps(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start <= b_end && b_start <= a_end
}

/// The process-wide region lease table.
pub fn global() -> &'static RegionLeaseRegistry {
    static REGISTRY: LazyLock<RegionLeaseRegistry> = LazyLock::new(RegionLeaseRegistry::new);
    &REGISTRY
}

/// The host-derived actor of the current tool call.
///
/// Independent runs carry their distinct `nativeDurableActor` in the execution
/// scope (the same value the host injects as `__rpi.actorId`); the top-level
/// session has no scope and is one actor per process. A lease therefore cannot
/// be released or spoofed by another worker typing an actor name.
pub fn current_actor() -> String {
    execution_actor().unwrap_or_else(|| MAIN_ACTOR.to_string())
}

/// The actor id of the top-level session.
pub const MAIN_ACTOR: &str = "main";

/// The actor carried by the execution scope, when one is installed.
///
/// Independent runs carry their distinct `nativeDurableActor` (the same value
/// the host injects as `__rpi.actorId`); the top-level session has no scope and
/// is one actor per process. Runtime actions dispatched on a fresh task have no
/// scope at all, so a host that forwards to this table must pass the actor it
/// captured with the invocation instead of reading it here.
pub fn execution_actor() -> Option<String> {
    rpi_agent::tool_execution_scope::execution_context().and_then(|context| {
        context
            .get("nativeDurableActor")
            .and_then(|actor| actor.as_str())
            .map(str::to_owned)
    })
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> RegionLeaseRegistry {
        let registry = RegionLeaseRegistry::new();
        registry.set_now(1_000_000);
        registry
    }

    #[test]
    fn an_intersecting_claim_from_another_actor_is_refused() {
        let registry = registry();
        registry
            .acquire("a", "f.rs", 10, 20, Some("parser"))
            .unwrap();
        assert_eq!(
            registry.acquire("b", "f.rs", 21, 30, None).unwrap().start,
            21
        );
        assert_eq!(registry.acquire("b", "f.rs", 1, 9, None).unwrap().end, 9);
        let conflict = registry.acquire("b", "f.rs", 20, 25, None).unwrap_err();
        assert_eq!(conflict.holder, "a");
        assert_eq!((conflict.start, conflict.end), (10, 20));
        assert_eq!(conflict.intent.as_deref(), Some("parser"));
        assert!(conflict.describe("f.rs").contains("held by a"));
    }

    #[test]
    fn an_actor_may_replace_or_refresh_its_own_region() {
        let registry = registry();
        registry.acquire("a", "f.rs", 10, 20, None).unwrap();
        registry.acquire("a", "f.rs", 15, 25, None).unwrap();
        let leases = registry.list(Some("f.rs"));
        assert_eq!(leases.len(), 1);
        assert_eq!((leases[0].start, leases[0].end), (15, 25));
    }

    #[test]
    fn leases_expire_after_the_ttl() {
        let registry = registry();
        registry.acquire("a", "f.rs", 1, 5, None).unwrap();
        registry.set_now(1_000_000 + LEASE_TTL_MS);
        assert!(registry.list(Some("f.rs")).is_empty());
        assert!(registry.acquire("b", "f.rs", 1, 5, None).is_ok());
    }

    #[test]
    fn only_the_owner_can_release_or_renew_its_lease() {
        let registry = registry();
        registry.acquire("a", "f.rs", 1, 5, None).unwrap();
        assert_eq!(registry.release("b", "f.rs", None), 0);
        assert_eq!(registry.renew("b", "f.rs"), 0);
        assert!(registry.check("b", "f.rs", 1, 5).is_err());

        registry.set_now(1_000_000 + LEASE_TTL_MS - 1);
        assert_eq!(registry.renew("a", "f.rs"), 1);
        registry.set_now(1_000_000 + LEASE_TTL_MS + 10);
        assert_eq!(registry.list(Some("f.rs")).len(), 1);
        assert_eq!(registry.release("a", "f.rs", Some((1, 3))), 1);
        assert!(registry.list(Some("f.rs")).is_empty());
    }

    #[test]
    fn an_edit_shifts_later_leases_and_leaves_earlier_ones() {
        let registry = registry();
        registry.acquire("b", "f.rs", 4, 5, None).unwrap();
        registry.acquire("c", "f.rs", 10, 12, None).unwrap();
        // Actor a inserts two lines at old line 1.
        registry.shift_after_edit("a", "f.rs", 1, 1, 2);
        let leases = registry.list(Some("f.rs"));
        let b = leases.iter().find(|lease| lease.actor == "b").unwrap();
        let c = leases.iter().find(|lease| lease.actor == "c").unwrap();
        assert_eq!((b.start, b.end), (6, 7));
        assert_eq!((c.start, c.end), (12, 14));
        // Now a edit at old line 6 overlaps b's shifted lease.
        let conflict = registry.check("a", "f.rs", 6, 6).unwrap_err();
        assert_eq!(conflict.holder, "b");
    }

    #[test]
    fn the_holders_own_lease_follows_its_own_edit() {
        let registry = registry();
        registry.acquire("a", "f.rs", 6, 9, None).unwrap();
        // Inserting one line above the lease moves it, not just other actors'.
        registry.shift_after_edit("a", "f.rs", 1, 1, 1);
        let own = &registry.list(Some("f.rs"))[0];
        assert_eq!((own.start, own.end), (7, 10));
        // Editing inside the lease grows it: an inserted line belongs to the
        // region the holder reserved.
        registry.shift_after_edit("a", "f.rs", 8, 8, 2);
        let own = &registry.list(Some("f.rs"))[0];
        assert_eq!((own.start, own.end), (7, 12));
        // Deleting inside the lease shrinks it again.
        registry.shift_after_edit("a", "f.rs", 9, 10, -2);
        let own = &registry.list(Some("f.rs"))[0];
        assert_eq!((own.start, own.end), (7, 10));
    }

    #[test]
    fn check_any_refuses_whole_file_writes_over_any_other_lease() {
        let registry = registry();
        assert!(registry.check_any("a", "f.rs").is_ok());
        registry.acquire("b", "f.rs", 50, 60, None).unwrap();
        assert!(registry.check_any("a", "f.rs").is_err());
        assert!(registry.check_any("b", "f.rs").is_ok());
    }

    #[test]
    fn overlapping_ranges_are_inclusive() {
        assert!(overlaps(1, 5, 5, 9));
        assert!(overlaps(5, 9, 1, 5));
        assert!(!overlaps(1, 4, 5, 9));
        assert!(!overlaps(6, 9, 1, 5));
    }
}
