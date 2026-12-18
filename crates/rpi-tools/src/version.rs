//! Content-derived file versions for optimistic-concurrency edits.
//!
//! A version identifies **bytes**, not a point in time: the same content always
//! yields the same version, across sessions, child runs and processes. `read`
//! reports the version it observed, and `write` can require that version through
//! `expectVersion`, which turns the per-path mutation queue into a
//! compare-and-swap instead of a blind overwrite.
//!
//! - `c1:<hex>` is a strong version: SHA-256 over the whole file content.
//! - `w1:<hex>` is a weak version: size + mtime, used when hashing the whole
//!   file would defeat the streaming read path. Two same-size writes within one
//!   millisecond can share a weak version; the distinct prefix keeps that limit
//!   visible to callers instead of hiding it.
//! - [`VERSION_NONE`] is the version of a file that does not exist, so creating
//!   a file can be guarded too.

use tokio_util::sync::CancellationToken;

use crate::env::{ExecutionEnv, FileInfo, FileKind};
use crate::error::{FileError, FileErrorCode};

/// Version of a path that does not exist. Passing it as `expectVersion`
/// requires the write to be a creation.
pub const VERSION_NONE: &str = "none";

/// Largest file that gets a strong content version. Bigger files use
/// [`weak_version`] so a version check never forces a whole-file read.
///
/// This must match the read tool's streaming threshold (`READ_CHUNK_BYTES`,
/// 64 KiB): both sides decide strong versus weak from the file size alone, so
/// the version `read` reports is always the version `current_version` computes.
pub const VERSION_HASH_MAX_BYTES: u64 = 64 * 1024;

/// Strong content version: stable for identical bytes on any host.
pub fn content_version(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    format!("c1:{}", short_hex(&digest))
}

/// Weak metadata version for files too large to hash on every read.
pub fn weak_version(info: &FileInfo) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(info.size.to_le_bytes());
    hasher.update(info.mtime_ms.to_le_bytes());
    format!("w1:{}", short_hex(&hasher.finalize()))
}

/// Compare an `expectVersion` argument with the observed version. Empty or
/// whitespace expectations never match, so a malformed guard cannot silently
/// disable the check.
pub fn version_matches(expected: &str, actual: &str) -> bool {
    let expected = expected.trim();
    !expected.is_empty() && expected == actual
}

/// Resolve the version a compare-and-swap should compare against, reading the
/// content only when it is small enough to hash.
pub async fn current_version(
    env: &dyn ExecutionEnv,
    path: &str,
    cancel: Option<&CancellationToken>,
) -> Result<String, FileError> {
    let info = match env.file_info(path, cancel).await {
        Ok(info) => info,
        Err(error) if error.code == FileErrorCode::NotFound => {
            return Ok(VERSION_NONE.to_string());
        }
        Err(error) => return Err(error),
    };
    if !matches!(info.kind, FileKind::File | FileKind::Symlink) {
        return Err(FileError::new(
            FileErrorCode::Invalid,
            format!("Could not version {path}: path is not a file."),
        ));
    }
    if info.size > VERSION_HASH_MAX_BYTES {
        return Ok(weak_version(&info));
    }
    match env.read_binary_file(path, cancel).await {
        Ok(bytes) => Ok(content_version(&bytes)),
        Err(error) if error.code == FileErrorCode::NotFound => Ok(VERSION_NONE.to_string()),
        Err(error) => Err(error),
    }
}

fn short_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for byte in digest.iter().take(8) {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(size: u64, mtime_ms: i64) -> FileInfo {
        FileInfo {
            name: "note.txt".into(),
            path: std::path::PathBuf::from("/tmp/note.txt"),
            kind: FileKind::File,
            size,
            mtime_ms,
        }
    }

    #[test]
    fn content_version_is_deterministic_and_content_sensitive() {
        let version = content_version(b"alpha\n");
        assert_eq!(version, content_version(b"alpha\n"));
        assert_ne!(version, content_version(b"beta\n"));
        assert!(version.starts_with("c1:"), "version was {version}");
        assert_eq!(version.len(), 3 + 16);
    }

    #[test]
    fn weak_version_tracks_size_and_mtime() {
        let version = weak_version(&info(10, 1000));
        assert!(version.starts_with("w1:"));
        assert_eq!(version, weak_version(&info(10, 1000)));
        assert_ne!(version, weak_version(&info(11, 1000)));
        assert_ne!(version, weak_version(&info(10, 1001)));
    }

    #[test]
    fn matching_rejects_blank_expectations() {
        assert!(version_matches("c1:abc", "c1:abc"));
        assert!(version_matches(" c1:abc ", "c1:abc"));
        assert!(!version_matches("", "c1:abc"));
        assert!(!version_matches("   ", "c1:abc"));
        assert!(!version_matches("c1:abd", "c1:abc"));
        assert!(version_matches(VERSION_NONE, VERSION_NONE));
    }

    #[tokio::test]
    async fn current_version_covers_missing_small_and_large_files() {
        let env = crate::InMemoryExecutionEnv::with_cwd("/tmp/work".into());
        assert_eq!(
            current_version(&env, "missing.txt", None).await.unwrap(),
            VERSION_NONE
        );

        env.seed_file("/tmp/work/note.txt", b"alpha\n".to_vec())
            .await;
        assert_eq!(
            current_version(&env, "note.txt", None).await.unwrap(),
            content_version(b"alpha\n")
        );

        let big = vec![b'x'; (VERSION_HASH_MAX_BYTES + 1) as usize];
        env.seed_file("/tmp/work/big.txt", big.clone()).await;
        let large = current_version(&env, "big.txt", None).await.unwrap();
        assert!(large.starts_with("w1:"), "large version was {large}");
    }
}
