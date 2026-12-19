//! Scoped projection counters. The owner merges per-thread totals only after
//! a job has retired. No global counter or mutex in the row kernels.
use crate::gguf::Kind;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Open profiles on any thread. A thread opens its own before it records, so
/// relaxed order suffices and unprofiled rows skip the thread-local access.
static OPEN: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelEntry {
    pub operation: &'static str,
    pub format: &'static str,
    pub path: &'static str,
    pub fallback: Option<&'static str>,
    pub rows: u64,
    pub tokens: u64,
    pub row_bytes: u64,
    pub calls: u64,
    pub weight_bytes: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct KernelProfile(Vec<KernelEntry>);
impl KernelProfile {
    pub fn entries(&self) -> impl Iterator<Item = &KernelEntry> {
        self.0.iter()
    }
    pub fn merge(&mut self, other: &Self) {
        for &entry in other.entries() {
            self.add(entry);
        }
    }
    fn add(&mut self, e: KernelEntry) {
        if let Some(old) = self.0.iter_mut().rev().find(|v| {
            (v.rows, v.tokens, v.row_bytes) == (e.rows, e.tokens, e.row_bytes)
                && v.operation == e.operation
                && v.format == e.format
                && v.path == e.path
                && v.fallback == e.fallback
        }) {
            old.calls = old.calls.saturating_add(e.calls);
            old.weight_bytes = old.weight_bytes.saturating_add(e.weight_bytes);
        } else {
            self.0.push(e);
        }
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<KernelProfile>> = const { RefCell::new(None) };
    static HEAD: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread is projecting vocabulary scores. Jobs that run
/// on peers capture this at publication and re-enter the scope on each peer.
#[inline]
pub fn is_head() -> bool {
    HEAD.get()
}

/// Label a vocabulary projection independently of format or shape. The
/// same quantized format may also be used in ordinary transformer layers.
pub fn with_head<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HEAD.set(self.0);
        }
    }
    let _previous = Restore(HEAD.replace(true));
    run()
}

/// Restore the outer scope even when a kernel callback unwinds.
pub fn profile<T>(run: impl FnOnce() -> T) -> (T, KernelProfile) {
    struct Restore(Option<KernelProfile>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0.take());
            OPEN.fetch_sub(1, Ordering::Relaxed);
        }
    }
    OPEN.fetch_add(1, Ordering::Relaxed);
    let mut previous = Restore(ACTIVE.replace(Some(KernelProfile::default())));
    let value = run();
    let result = ACTIVE.take().unwrap_or_default();
    if let Some(outer) = &mut previous.0 {
        outer.merge(&result);
    }
    (value, result)
}

#[inline]
pub(crate) fn record(kind: Kind, path: &'static str, rows: usize, tokens: usize, stride: usize) {
    if OPEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    ACTIVE.with_borrow_mut(|active| {
        let Some(counters) = active else { return };
        let format = match kind {
            Kind::Q4_0 => "Q4_0",
            Kind::Q4_1 => "Q4_1",
            Kind::Q5_0 => "Q5_0",
            Kind::Q8_0 => "Q8_0",
            Kind::Q4K => "Q4_K",
            Kind::Q5K => "Q5_K",
            Kind::Q6K => "Q6_K",
            Kind::IQ4NL => "IQ4_NL",
            Kind::IQ4XS => "IQ4_XS",
            Kind::F32 => "F32",
            Kind::F16 => "F16",
            Kind::BF16 => "BF16",
            Kind::Q5_1 => "Q5_1",
            Kind::Q2K => "Q2_K",
            Kind::Q3K => "Q3_K",
        };
        let fallback = match path {
            "scalar" | "scalar_panel" => Some("no_matching_simd_path"),
            "scalar_gemm" => Some("gemm_layout"),
            "neon" | "neon_panel" if crate::arm_isa::capabilities().requested == "neon" => None,
            "neon" | "neon_panel" => Some("no_dotprod"),
            _ => None,
        };
        counters.add(KernelEntry {
            operation: if is_head() { "head" } else { "projection" },
            format,
            path,
            fallback,
            rows: rows as u64,
            tokens: tokens as u64,
            row_bytes: stride as u64,
            calls: 1,
            weight_bytes: (stride as u64).saturating_mul(rows as u64),
        });
    })
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn arm_dot() -> &'static str {
    if crate::arm_isa::capabilities().dotprod {
        "dotprod_sdot"
    } else {
        "neon"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_format_and_shape_remain_separate_across_head_scopes() {
        let row = || record(Kind::Q8_0, "scalar", 1, 1, 34);
        let (_, counts) = profile(|| {
            row();
            with_head(|| {
                with_head(row);
                assert!(is_head());
                assert!(!std::thread::spawn(is_head).join().unwrap());
            });
            assert!(std::panic::catch_unwind(|| with_head(|| panic!("unwind"))).is_err());
            assert!(!is_head());
            row();
        });
        let entries: Vec<_> = counts.entries().map(|e| (e.operation, e.calls)).collect();
        assert_eq!(entries, [("projection", 2), ("head", 1)]);
    }

    #[test]
    fn scopes_are_isolated_and_unwind_safe() {
        let row = || record(Kind::Q4K, "scalar", 2, 4, 144);
        let (_, counts) = profile(|| {
            row();
            let (_, inner) = profile(row);
            assert_eq!(inner.entries().next().unwrap().calls, 1);
            std::thread::spawn(row).join().unwrap();
            let _ = std::panic::catch_unwind(|| profile(|| panic!("test unwind")));
            row();
        });
        let first = counts.entries().next().unwrap();
        assert_eq!((first.calls, first.weight_bytes), (3, 864));
        assert!(first.fallback.is_some());
        assert!(ACTIVE.with_borrow(Option::is_none));
    }
}
