//! Build one large vector on the threads of a caller-owned pool.
use std::mem::MaybeUninit;

/// Runs the chunks of a slice, on any threads.
///
/// # Safety
/// When `fill` returns `Ok`, `work` must have returned `Ok` exactly once for
/// every chunk of `items`, with the index of that chunk, and every call must
/// have ended.
pub unsafe trait Fill {
    fn fill<T: Send>(
        &mut self,
        items: &mut [T],
        chunk: usize,
        work: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String>;
}

/// Everything on the calling thread.
pub struct Serial;

// SAFETY: the loop visits each chunk once and stops at the first error.
unsafe impl Fill for Serial {
    fn fill<T: Send>(
        &mut self,
        items: &mut [T],
        chunk: usize,
        work: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        for (i, part) in items.chunks_mut(chunk).enumerate() {
            work(i, part)?;
        }
        Ok(())
    }
}

/// About this many bytes per claim.
const CLAIM: usize = 128 << 10;

/// `make(0..len)` in order. Chunks hold whole runs of `run` items.
pub(super) fn collect<T: Send>(
    len: usize,
    run: usize,
    fill: &mut impl Fill,
    make: impl Fn(usize) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let mut items: Vec<T> = Vec::new();
    items
        .try_reserve_exact(len)
        .map_err(|_| "repack allocation failed")?;
    let run = run.max(1);
    let chunk = (CLAIM / size_of::<T>().max(1)).max(1).next_multiple_of(run);
    fill.fill(
        &mut items.spare_capacity_mut()[..len],
        chunk,
        |i, part: &mut [MaybeUninit<T>]| {
            for (j, item) in part.iter_mut().enumerate() {
                item.write(make(i * chunk + j)?);
            }
            Ok(())
        },
    )?;
    // SAFETY: the capacity is at least `len`, and by the contract of `Fill`
    // every chunk was written to its end.
    unsafe { items.set_len(len) };
    Ok(items)
}

/// Replace every group of eight rows of `stride` bytes by its repacked form,
/// which takes the same room. A row holds blocks of `B` bytes, and `pack` turns
/// the block of each row at one position into the `G` bytes stored there. After
/// an error some groups are converted and some are not.
pub(super) fn place<const B: usize, const G: usize, T>(
    data: &mut [u8],
    stride: usize,
    fill: &mut impl Fill,
    pack: impl Fn([&[u8; B]; 8]) -> Result<T, String> + Sync,
) -> Result<(), String> {
    const { assert!(8 * B == G && size_of::<T>() == G && align_of::<T>() == 1) }
    let group = stride.checked_mul(8).filter(|&n| n != 0);
    let Some(group) = group.filter(|&n| stride.is_multiple_of(B) && data.len().is_multiple_of(n))
    else {
        return Err("matrix cannot be repacked in place".into());
    };
    let chunk = group * (CLAIM / group).max(1);
    fill.fill(data, chunk, |_, part| {
        let mut old = vec![0; group];
        for rows in part.chunks_exact_mut(group) {
            old.copy_from_slice(rows);
            for (i, out) in rows.as_chunks_mut::<G>().0.iter_mut().enumerate() {
                let group = pack(std::array::from_fn(|r| {
                    old[r * stride + i * B..].first_chunk().unwrap()
                }))?;
                // SAFETY: `T` has the size of `out` and no alignment. Both
                // callers pass structs of byte arrays, which have no padding.
                unsafe { out.as_mut_ptr().cast::<T>().write(group) };
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_in_order_and_reports_errors() {
        for (len, run) in [(0, 1), (1, 7), (50_000, 3), (70_001, 1000)] {
            let v = collect(len, run, &mut Serial, Ok).unwrap();
            assert!(v.into_iter().eq(0..len));
        }
        let failed = collect(50_000, 3, &mut Serial, |i| {
            if i == 40_000 {
                Err("stop".to_string())
            } else {
                Ok(i)
            }
        });
        assert_eq!(failed.unwrap_err(), "stop");
    }
}
