//! Admission precedes identity verification. A matching length authorizes only
//! a bounded allocation. The whole-file SHA-256 still gates all GGUF parsing.
use super::{Model, Result, stream::PAGE};
use crate::resources::WEIGHT_HEADROOM;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

/// Elapsed times for the initial load. Hashing pages on a worker can overlap
/// reading and hashing the whole file. Use `total` for end-to-end wall time.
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
pub(super) const MAX_SIZE: u64 = 2_497_280_256;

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
    size: u64,
    arch: &'static str,
    // Upper bound on total KV row width over all layers. Count even the
    // convolution layers here. Request admission uses the actual layer plan.
    kv_rows: u64,
}

const KNOWN: &[Checkpoint] = &[
    Checkpoint {
        digest: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        size: 1_107_409_472,
        arch: "qwen3",
        kv_rows: 28 * 1024,
    },
    Checkpoint {
        digest: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        size: MAX_SIZE,
        arch: "qwen3",
        kv_rows: 36 * 1024,
    },
    Checkpoint {
        digest: "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
        size: 730_895_168,
        arch: "lfm2",
        kv_rows: 16 * 320,
    },
    Checkpoint {
        digest: "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
        size: 105_454_432,
        arch: "llama",
        kv_rows: 30 * 192,
    },
];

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
        if !limits.valid() || !(PAGE..=8 << 20).contains(&tile) || !(1..=64).contains(&cpu_threads)
        {
            return false;
        }
        let Some(checkpoint) = KNOWN.iter().find(|c| c.size == size) else {
            return false;
        };
        // Two fp16 vectors per position, plus page directories, convolution
        // state, score buffers and up to 384 KiB of scratch per batch row.
        let positions = limits.context.next_multiple_of(super::kv::PAGE) as u64;
        let workspace =
            checkpoint.kv_rows * positions * 4 + 16 * MIB + (384 << 10) * limits.batch as u64;
        available
            .and_then(|n| n.checked_sub(limits.reserve.max(WEIGHT_HEADROOM)))
            .is_some_and(|n| n >= size + overhead(size, tile, cpu_threads) + workspace)
    }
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
                if !KNOWN.iter().any(|c| c.size == size) {
                    // The layer plan is unknown until the file is parsed, so
                    // the KV and scratch cost cannot be added yet. Reading
                    // straight into the final allocation avoids a second
                    // whole-file read at the first request. The load rechecks
                    // the actual request cost and releases the copy if needed.
                    if free.saturating_sub(limits.reserve.max(WEIGHT_HEADROOM)) < size + overhead {
                        return Ok(Retention::Retry("unknown_size"));
                    }
                    return Ok(Retention::Resident);
                }
                Model::can_retain_at_open(size, tile, threads, limits, available)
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
        let wrong_file = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert_eq!(
            open(&wrong_file, false).err().as_deref(),
            Some("unverified streaming checkpoint")
        );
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
