//! Admission precedes identity verification. A matching length authorizes only
//! a bounded allocation. Every byte is covered by a SHA-256 page digest, and
//! the digest of those names the file. Only files that may be on the older
//! whole-file lists are hashed a second time, in one piece.
use super::{Model, Result, stream::PAGE};
use crate::resources::WEIGHT_HEADROOM;
use sha2::{Digest, Sha256};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

/// Elapsed times for the initial load. Threads that read and hash pages report
/// the sum of their times. Use `total` for end-to-end wall time.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadProfile {
    pub file_open: Duration,
    pub read: Duration,
    pub file_hash: Duration,
    pub page_hash: Duration,
    pub parse: Duration,
    pub pool_setup: Duration,
    /// Worker creation and initialization, excluding the weight reader.
    pub pool_creation: Duration,
    pub retention: Duration,
    pub total: Duration,
    pub bytes_read: u64,
    pub retained_bytes: u64,
    pub retention_reason: &'static str,
}

pub(super) const HEADER: usize = 16 << 20;
const MIB: u64 = 1 << 20;
/// Memory admission decides what is kept. This only bounds the page table.
pub(super) const MAX_SIZE: u64 = 8 << 30;

/// Largest sequence and batch expected by this session and the number of
/// bytes reserved for other uses. Actual requests are independently checked.
#[derive(Debug, Clone, Copy)]
pub struct SessionLimits {
    pub context: usize,
    pub batch: usize,
    pub reserve: u64,
}

impl SessionLimits {
    pub(super) fn maximum(reserve: u64) -> Self {
        Self {
            context: 8192,
            batch: super::MAX_BATCH,
            reserve,
        }
    }

    fn valid(self) -> bool {
        (1..=8192).contains(&self.context)
            && (1..=self.context.min(super::MAX_BATCH)).contains(&self.batch)
    }
}

struct Checkpoint {
    digest: &'static str,
    /// `page_identity` of the same file.
    pages: &'static str,
    size: u64,
    arch: &'static str,
    // Upper bound on total KV row width over all layers. Count even the
    // convolution layers here. Request admission uses the actual layer plan.
    kv_rows: u64,
}

const KNOWN: &[Checkpoint] = &[
    Checkpoint {
        digest: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        pages: "a6b7c8bd68625c6ba7aea1878c1fd20bde7b01ccb63cef6ae40cac1b3643bcc3",
        size: 1_107_409_472,
        arch: "qwen3",
        kv_rows: 28 * 1024,
    },
    Checkpoint {
        digest: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        pages: "f03c831fbf64d3dbf2675cf7ac539380ac160002deb5561305a40c2e5e3ac5e1",
        size: 2_497_280_256,
        arch: "qwen3",
        kv_rows: 36 * 1024,
    },
    Checkpoint {
        digest: "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
        pages: "7efc12d4b93d2335d46ff198af1af85e3cdb8651edd5ba7324e7164cd33ec4d5",
        size: 730_895_168,
        arch: "lfm2",
        kv_rows: 16 * 320,
    },
    Checkpoint {
        digest: "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
        pages: "8db162c41697e178d3ba4e287a35172f0d1c326569b32d0375f30a98b309d0ad",
        size: 105_454_432,
        arch: "llama",
        kv_rows: 30 * 192,
    },
];

pub(super) fn hex(hash: impl AsRef<[u8]>) -> String {
    hash.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// Threads for the load itself. Nothing else runs yet, and free cores take
/// blocks as they can, so the slower ones help too.
#[cfg(unix)]
pub(super) fn threads(session: usize) -> usize {
    std::thread::available_parallelism().map_or(session, |n| n.get().clamp(session, 8.max(session)))
}

/// SHA-256 of the page digests in file order, so it covers every byte and the
/// pages can be hashed on several threads.
pub(super) fn page_identity(pages: &[[u8; 32]]) -> String {
    hex(Sha256::digest(pages.as_flattened()))
}

/// The name of a verified file: the SHA-256 of a listed one, otherwise its
/// `page_identity`. `whole` is only asked for a file that could be listed by
/// its SHA-256 alone.
pub(super) fn name(
    pages: &[[u8; 32]],
    size: u64,
    arch: Option<&str>,
    whole: impl FnOnce() -> String,
) -> String {
    let identity = page_identity(pages);
    if let Some(known) = KNOWN.iter().find(|c| c.pages == identity && c.size == size) {
        return known.digest.into();
    }
    if known_size(size) || matches!(arch, Some("lfm2" | "llama")) {
        let whole = whole();
        if matches!(identify(&whole, size), Ok(Some(_)) | Err(_)) {
            return whole;
        }
    }
    identity
}

pub(super) fn identify(digest: &str, size: u64) -> Result<Option<&'static str>> {
    if let Some(checkpoint) = KNOWN.iter().find(|c| c.digest == digest) {
        if size != checkpoint.size {
            return Err("checkpoint length mismatch".into());
        }
        return Ok(Some(checkpoint.arch));
    }
    // Legacy profiles without independently confirmed sizes first use the
    // bounded header path. They can still be promoted after verification.
    Ok(match digest {
        "f4ef55b8a42ef4df4b1a53e6007a4c707019b18eb23e42d3d9f163ea12c33eff" => Some("lfm2"),
        hash if Model::is_smollm2_digest(hash) => Some("llama"),
        _ => None,
    })
}

/// Whether admission could price this length from the list.
pub(super) fn known_size(size: u64) -> bool {
    KNOWN.iter().any(|c| c.size == size)
}

pub(super) fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    Ok(())
}

fn overhead(size: u64, tile: usize, threads: usize) -> u64 {
    let pages = size.div_ceil(PAGE as u64) * 32;
    // Two verification blocks, reader scratch, verifier and reader stacks,
    // worker stacks plus thread-local scratch, two tiles and hot tensor cache.
    let scratch = 6 * MIB + PAGE as u64 + threads.min(64) as u64 * (512 << 10);
    // GGUF metadata, tokenizer tables and merge maps, compiled layer plan.
    let parse = 96 * MIB;
    pages + scratch + parse + 2 * tile as u64 + MIB
}

impl Model {
    /// A provisional preflight for caller-approved alternatives. Rechecked
    /// using the metadata of the file actually opened by the decoder.
    pub fn can_retain_at_open(
        size: u64,
        tile: usize,
        cpu_threads: usize,
        limits: SessionLimits,
        available: Option<u64>,
    ) -> bool {
        if !limits.valid()
            || size == 0
            || size > MAX_SIZE.min(isize::MAX as u64)
            || !(PAGE..=8 << 20).contains(&tile)
            || !(1..=64).contains(&cpu_threads)
        {
            return false;
        }
        // Two fp16 vectors per position, plus page directories, convolution
        // state, score buffers and up to 384 KiB of scratch per batch row.
        // For a new size the loader rechecks the actual workspace after parsing.
        let workspace = KNOWN
            .iter()
            .find(|c| c.size == size)
            .map_or(0, |checkpoint| {
                let positions = limits.context.next_multiple_of(super::kv::PAGE) as u64;
                checkpoint.kv_rows * positions * 4 + 16 * MIB + (384 << 10) * limits.batch as u64
            });
        available
            .and_then(|n| n.checked_sub(limits.reserve.max(WEIGHT_HEADROOM)))
            .is_some_and(|n| n >= size + overhead(size, tile, cpu_threads) + workspace)
    }
}

/// Whether a session still fits beside weights that are already in memory.
/// `free` was measured with them loaded, so their size is not added again.
pub(super) fn session_fits(workspace: u64, reserve: u64, free: u64) -> bool {
    free.saturating_sub(reserve.max(WEIGHT_HEADROOM)) >= workspace
}

pub(super) enum Admission {
    Session { limits: SessionLimits, stream: bool },
    Budget(usize),
}

#[derive(Debug, PartialEq)]
pub(super) enum Retention {
    Stream,
    Retry(&'static str),
    Resident,
}

impl Retention {
    pub(super) fn reason(&self) -> &'static str {
        match self {
            Self::Stream => "stream",
            Self::Retry(reason) => reason,
            Self::Resident => "resident",
        }
    }
}

impl Admission {
    pub(super) fn plan(
        self,
        length: usize,
        tile: usize,
        threads: usize,
        available: Option<u64>,
    ) -> Result<Retention> {
        let size = length as u64;
        let (reserve, wanted) = match self {
            Self::Session { limits, stream } => {
                if !limits.valid() {
                    return Err("invalid session context or batch".into());
                }
                (limits.reserve, !stream)
            }
            Self::Budget(limit) => (0, length <= limit),
        };
        let overhead = overhead(size, tile, threads);
        let fallback = (overhead + size.min(HEADER as u64))
            .checked_add(reserve)
            .ok_or("streaming verification and reserve overflow")?;
        if available.is_some_and(|free| free < fallback) {
            return Err("insufficient memory for streaming verification and reserve".into());
        }
        if !wanted {
            return Ok(Retention::Stream);
        }
        if matches!(self, Self::Session { .. })
            && std::env::var("ML2_DEFER_RETENTION").as_deref() == Ok("1")
        {
            return Ok(Retention::Retry("deferred"));
        }
        let Some(free) = available else {
            return Ok(Retention::Retry("memory_unavailable"));
        };
        let fits = match self {
            Self::Session { limits, .. } => {
                let fits = Model::can_retain_at_open(size, tile, threads, limits, available);
                if !fits && !known_size(size) {
                    return Ok(Retention::Retry("unknown_size"));
                }
                fits
            }
            // The low-level caller supplied its own weight ceiling. As before,
            // it has no session shape. The request will check the actual KV.
            Self::Budget(_) => free.saturating_sub(WEIGHT_HEADROOM) >= size + overhead,
        };
        Ok(if fits {
            Retention::Resident
        } else {
            Retention::Retry("insufficient_memory")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaded_weights_are_not_charged_twice() {
        let work = 480 * MIB;
        assert!(session_fits(work, 0, work + WEIGHT_HEADROOM));
        assert!(!session_fits(work, 0, work + WEIGHT_HEADROOM - 1));
        let reserve = WEIGHT_HEADROOM + MIB;
        assert!(session_fits(work, reserve, work + reserve));
        assert!(!session_fits(work, reserve, work + reserve - 1));
    }

    #[test]
    fn cancellation_precedes_io_and_unknown_digest_precedes_parsing() {
        use super::super::CpuSettings;
        use std::path::Path;
        let open = |path: &Path, cancel| {
            Model::open_for_session_cancellable(
                path,
                PAGE,
                CpuSettings::default(),
                0,
                false,
                &AtomicBool::new(cancel),
            )
        };
        assert_eq!(
            open(Path::new("missing.gguf"), true).err().as_deref(),
            Some("cancelled")
        );
        // Written here: the source tree is not there when tests run on a phone.
        let wrong_file = std::env::temp_dir().join(format!("ml2-wrong-{}", std::process::id()));
        std::fs::write(&wrong_file, "[package]\nname = \"not a model\"\n").unwrap();
        let result = open(&wrong_file, false);
        std::fs::remove_file(&wrong_file).unwrap();
        assert_eq!(
            result.err().as_deref(),
            Some("unverified streaming checkpoint")
        );
    }

    #[test]
    fn only_a_possible_list_entry_is_hashed_in_one_piece() {
        let pages = [[7; 32], [9; 32]];
        let identity = page_identity(&pages);
        assert_eq!(identity.len(), 64);
        assert_ne!(identity, page_identity(&[[9; 32], [7; 32]]));
        let never = || -> String { panic!("hashed twice") };
        assert_eq!(name(&pages, 12345, Some("qwen3"), never), identity);
        assert_eq!(name(&pages, 12345, None, never), identity);
        // A known length or an architecture with older lists asks for it, and
        // an unlisted answer keeps the page identity.
        for (size, arch) in [(KNOWN[0].size, None), (12345, Some("llama"))] {
            let asked = std::cell::Cell::new(false);
            let whole = || {
                asked.set(true);
                "0".repeat(64)
            };
            assert_eq!(name(&pages, size, arch, whole), identity);
            assert!(asked.get());
        }
        let listed = KNOWN[3].digest;
        assert_eq!(
            name(&pages, KNOWN[3].size, Some("llama"), || listed.into()),
            listed
        );
        for c in KNOWN {
            assert!(c.pages.len() == 64 && c.pages != c.digest);
        }
    }

    #[test]
    fn lengths_only_select_provisional_budgets() {
        for c in KNOWN {
            assert_eq!(identify(c.digest, c.size).unwrap(), Some(c.arch));
            assert!(identify(c.digest, c.size - 1).is_err());
            assert_eq!(identify("untrusted", c.size).unwrap(), None);
            let tile = MIB as usize;
            let peak = c.size + overhead(c.size, tile, 4) + c.kv_rows * 8192 * 4 + 64 * MIB;
            let fits = |reserve, free| {
                Model::can_retain_at_open(c.size, tile, 4, SessionLimits::maximum(reserve), free)
            };
            assert!(!fits(0, None));
            assert!(!fits(0, Some(peak + WEIGHT_HEADROOM - 1)));
            assert!(fits(0, Some(peak + WEIGHT_HEADROOM)));
            assert!(!fits(1024 * MIB, Some(peak + 1024 * MIB - 1)));
            assert!(fits(1024 * MIB, Some(peak + 1024 * MIB)));
            assert!(!fits(u64::MAX, Some(u64::MAX)));
        }
        assert!(!Model::can_retain_at_open(
            u64::MAX,
            PAGE,
            4,
            SessionLimits::maximum(0),
            Some(u64::MAX)
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn unlisted_large_candidates_get_only_a_provisional_memory_check() {
        let size = 6 << 30;
        let cost = size + overhead(size, PAGE, 4) + WEIGHT_HEADROOM;
        let fits = |available| {
            Model::can_retain_at_open(size, PAGE, 4, SessionLimits::maximum(0), available)
        };
        assert!(fits(Some(cost)));
        assert!(!fits(Some(cost - 1)));
        assert!(!fits(None));
        assert_eq!(
            Admission::Session {
                limits: SessionLimits::maximum(0),
                stream: false,
            }
            .plan(size as usize, PAGE, 4, Some(cost))
            .unwrap(),
            Retention::Resident
        );
    }

    #[test]
    fn low_memory_streams_or_rejects_before_reading() {
        let size = KNOWN[0].size as usize;
        let plan = |free| Admission::Budget(size).plan(size, PAGE, 1, free);
        assert!(plan(Some(1)).is_err());
        assert_eq!(plan(None).unwrap(), Retention::Retry("memory_unavailable"));
        assert_eq!(
            plan(Some(200 * MIB)).unwrap(),
            Retention::Retry("insufficient_memory")
        );
        assert_eq!(plan(Some(4096 * MIB)).unwrap(), Retention::Resident);
        assert_eq!(
            Admission::Budget(size - 1)
                .plan(size, PAGE, 1, Some(4096 * MIB))
                .unwrap(),
            Retention::Stream
        );
        let limits = SessionLimits {
            context: 1024,
            batch: 32,
            reserve: 512 * MIB,
        };
        assert!(Model::can_retain_at_open(
            size as u64,
            PAGE,
            4,
            limits,
            Some(2200 * MIB)
        ));
        assert!(!Model::can_retain_at_open(
            size as u64,
            PAGE,
            4,
            SessionLimits::maximum(limits.reserve),
            Some(2200 * MIB)
        ));
        assert!(
            Admission::Session {
                limits,
                stream: true
            }
            .plan(size, PAGE, 4, Some(520 * MIB))
            .is_err()
        );
        assert!(
            Admission::Session {
                limits: SessionLimits::maximum(u64::MAX),
                stream: false
            }
            .plan(size, PAGE, 4, None)
            .is_err()
        );
    }
}
