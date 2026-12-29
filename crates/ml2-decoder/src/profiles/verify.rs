//! Verify the file and derive page digests from exactly the same bytes.
//! Fully resident weights are read directly into their final allocation.
//! Streaming models keep only the header and use two rotating blocks.
use super::{
    LoadProfile, Result, check_cancel,
    stream::{PAGE, digest},
};
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    sync::{atomic::AtomicBool, mpsc::sync_channel},
    thread,
    time::Instant,
};
const BLOCK: usize = 1 << 20;
type Pages = Vec<[u8; 32]>;

pub(super) fn read(
    file: &mut impl Read,
    size: usize,
    keep: usize,
    prefix: &mut Vec<u8>,
    threads: usize,
    cancel: &AtomicBool,
    profile: &mut LoadProfile,
) -> Result<(Sha256, Pages)> {
    read_with_mode(
        file,
        size,
        keep,
        prefix,
        Mode {
            threads,
            direct: !crate::ablation::disabled("resident"),
        },
        cancel,
        profile,
    )
}

/// Zeroed bytes straight from the system, which hands out clean pages anyway.
#[cfg(unix)]
fn zeroed(size: usize) -> Option<Vec<u8>> {
    let layout = std::alloc::Layout::array::<u8>(size).ok()?;
    if size == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the layout is not empty. A non-null result is an initialized
    // allocation of `size` bytes with the layout `Vec` frees it with.
    unsafe {
        let data = std::alloc::alloc_zeroed(layout);
        (!data.is_null()).then(|| Vec::from_raw_parts(data, size, size))
    }
}

/// Build the tokenizer from the start of the file while the rest is read. The
/// caller compares the returned bytes with the verified ones. `None` leaves
/// the work, and any error message, to the ordinary path.
#[cfg(unix)]
pub(super) fn early_tokenizer(
    file: &std::fs::File,
    size: usize,
) -> Option<(Vec<u8>, crate::tokenizer::Tokenizer)> {
    use std::os::unix::fs::FileExt;
    let mut bytes = Vec::new();
    for limit in [8 << 20, super::loading::HEADER] {
        let (held, wanted) = (bytes.len(), limit.min(size));
        bytes.resize(wanted, 0);
        file.read_exact_at(&mut bytes[held..], held as u64).ok()?;
        if let Ok(header) = ml_tensor::gguf::Header::parse(&bytes) {
            let tokenizer = crate::tokenizer::Tokenizer::load(&header).ok()?;
            return Some((bytes, tokenizer));
        }
        if wanted == size {
            break;
        }
    }
    None
}

/// How much of a file of `size` bytes the system may keep cached while the
/// weights are also held in memory. Caching more than fits makes a phone swap
/// out the weights that were just read.
#[cfg(unix)]
pub(super) fn cached(size: usize, available: Option<u64>) -> usize {
    let Some(available) = available else {
        return size;
    };
    let spare = available.saturating_sub(crate::resources::WEIGHT_HEADROOM);
    usize::try_from(spare.saturating_sub(size as u64)).map_or(size, |n| n.min(size))
}

#[cfg(unix)]
enum BlockDigests<'a> {
    Compute(std::slice::ChunksMut<'a, [u8; 32]>),
    Verify(&'a [[u8; 32]]),
}

#[cfg(unix)]
fn fill_blocks(
    file: &std::fs::File,
    size: usize,
    cached: usize,
    prefix: &mut Vec<u8>,
    threads: usize,
    cancel: &AtomicBool,
    digests: BlockDigests<'_>,
) -> Result<[std::time::Duration; 2]> {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::Ordering;
    if !prefix.is_empty() || prefix.capacity() < size {
        return Err("checkpoint storage was not reserved".into());
    }
    // The reservation above was only a promise of memory, not touched yet.
    *prefix = Vec::new();
    let mut data = zeroed(size).ok_or("checkpoint storage was not reserved")?;
    let next = std::sync::Mutex::new((data.chunks_mut(BLOCK).enumerate(), digests));
    let stopped = AtomicBool::new(false);
    let work = || -> Result<[std::time::Duration; 2]> {
        let mut spent = [std::time::Duration::ZERO; 2];
        loop {
            let (i, block, mode) = {
                let mut guard = next.lock().map_err(|_| "load thread panicked")?;
                if stopped.load(Ordering::Relaxed) {
                    return Ok(spent);
                }
                let Some((i, block)) = guard.0.next() else {
                    return Ok(spent);
                };
                let mode = match &mut guard.1 {
                    BlockDigests::Compute(chunks) => Err(chunks
                        .next()
                        .ok_or("incomplete checkpoint integrity table")?),
                    BlockDigests::Verify(all) => {
                        let first = i * (BLOCK / PAGE);
                        let count = block.len().div_ceil(PAGE);
                        Ok(&all[first..first + count])
                    }
                };
                (i, block, mode)
            };
            if let Err(err) = check_cancel(cancel) {
                stopped.store(true, Ordering::Relaxed);
                return Err(err);
            }
            let started = Instant::now();
            if let Err(err) = file
                .read_exact_at(block, (i * BLOCK) as u64)
                .map_err(|e| e.to_string())
            {
                stopped.store(true, Ordering::Relaxed);
                return Err(err);
            }
            let read = Instant::now();
            match mode {
                Err(out) => {
                    for (page, slot) in block.chunks(PAGE).zip(out) {
                        *slot = digest(page);
                    }
                }
                Ok(expected) => {
                    for (page, want) in block.chunks(PAGE).zip(expected) {
                        if digest(page) != *want {
                            stopped.store(true, Ordering::Relaxed);
                            return Err("checkpoint weights changed, reopen model".into());
                        }
                    }
                }
            }
            spent[0] += read - started;
            spent[1] += read.elapsed();
            if i * BLOCK >= cached {
                ml2_hardware::memory::drop_cached(file, i * BLOCK, block.len());
            }
        }
    };
    let spent = thread::scope(|scope| -> Result<[std::time::Duration; 2]> {
        let workers = (1..threads.max(1))
            .map(|_| {
                thread::Builder::new()
                    .name("ml2-load".into())
                    .spawn_scoped(scope, work)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut first = work();
        for worker in workers {
            let other = worker
                .join()
                .unwrap_or_else(|_| Err("load thread panicked".into()));
            first = first.and_then(|a| other.map(|b| [a[0] + b[0], a[1] + b[1]]));
        }
        first
    })?;
    check_cancel(cancel)?;
    *prefix = data;
    Ok(spent)
}

/// Read and hash blocks of the file on `threads` threads, straight into the
/// final allocation. Whichever thread is free takes the next block, so slower
/// cores only take fewer of them. The system's cached copy is dropped from
/// byte `cached` on.
#[cfg(unix)]
pub(super) fn read_blocks(
    file: &std::fs::File,
    size: usize,
    cached: usize,
    prefix: &mut Vec<u8>,
    threads: usize,
    cancel: &AtomicBool,
    profile: &mut LoadProfile,
) -> Result<Pages> {
    let mut pages: Pages = Vec::new();
    pages
        .try_reserve_exact(size.div_ceil(PAGE))
        .map_err(|e| e.to_string())?;
    pages.resize(size.div_ceil(PAGE), [0; 32]);
    [profile.read, profile.page_hash] = fill_blocks(
        file,
        size,
        cached,
        prefix,
        threads,
        cancel,
        BlockDigests::Compute(pages.chunks_mut(BLOCK / PAGE)),
    )?;
    profile.bytes_read = size as u64;
    Ok(pages)
}

/// Read blocks of the file in parallel on `threads` threads straight into the
/// final allocation, verifying every 64 KiB page against `expected`.
#[cfg(unix)]
pub(super) fn read_blocks_verified(
    file: &std::fs::File,
    size: usize,
    cached: usize,
    prefix: &mut Vec<u8>,
    threads: usize,
    expected: &[[u8; 32]],
    cancel: &AtomicBool,
) -> Result<()> {
    if expected.len() != size.div_ceil(PAGE) {
        return Err("incomplete checkpoint integrity table".into());
    }
    fill_blocks(
        file,
        size,
        cached,
        prefix,
        threads,
        cancel,
        BlockDigests::Verify(expected),
    )?;
    Ok(())
}

struct Mode {
    threads: usize,
    direct: bool,
}

// A rolling window of immutable blocks from the final allocation. Each
// verifier consumes the same slices in order. Backpressure bounds how far
// reads can get ahead of either digest and keeps cancellation responsive.
fn pipeline(
    file: &mut impl Read,
    size: usize,
    prefix: &mut Vec<u8>,
    cancel: &AtomicBool,
    profile: &mut LoadProfile,
    pages: &mut Pages,
) -> Result<Sha256> {
    debug_assert!(prefix.is_empty() && prefix.capacity() >= size);
    let storage = &mut prefix.spare_capacity_mut()[..size];
    let hash = thread::scope(|scope| -> Result<Sha256> {
        let (whole, blocks) = sync_channel::<&[u8]>(1);
        let (parts, chunks) = sync_channel::<&[u8]>(1);
        let worker = thread::Builder::new()
            .name("ml2-sha".into())
            .spawn_scoped(scope, move || {
                let mut hash = Sha256::new();
                let mut elapsed = std::time::Duration::ZERO;
                for block in blocks {
                    let started = Instant::now();
                    hash.update(block);
                    elapsed += started.elapsed();
                }
                (hash, elapsed)
            })
            .map_err(|e| e.to_string())?;
        let verifier = thread::Builder::new()
            .name("ml2-pages".into())
            .spawn_scoped(scope, move || {
                let mut elapsed = std::time::Duration::ZERO;
                for block in chunks {
                    let started = Instant::now();
                    pages.extend(block.chunks(PAGE).map(digest));
                    elapsed += started.elapsed();
                }
                elapsed
            })
            .map_err(|e| e.to_string())?;
        for chunk in storage.chunks_mut(BLOCK) {
            check_cancel(cancel)?;
            let started = Instant::now();
            chunk.fill(std::mem::MaybeUninit::new(0));
            // SAFETY: every byte in this disjoint block was initialized above.
            let block = unsafe { chunk.assume_init_mut() };
            file.read_exact(block).map_err(|e| e.to_string())?;
            profile.read += started.elapsed();
            profile.bytes_read += block.len() as u64;
            whole.send(block).map_err(|_| "file verification stopped")?;
            parts.send(block).map_err(|_| "page verification stopped")?;
        }
        drop((whole, parts));
        let (hash, elapsed) = worker.join().map_err(|_| "file verifier panicked")?;
        profile.file_hash = elapsed;
        profile.page_hash = verifier.join().map_err(|_| "page verifier panicked")?;
        check_cancel(cancel)?;
        Ok(hash)
    })?;
    // SAFETY: every chunk in the reserved range was initialized, read in
    // full and joined above. No partial buffer is published on error.
    unsafe { prefix.set_len(size) };
    Ok(hash)
}

fn read_with_mode(
    file: &mut impl Read,
    size: usize,
    keep: usize,
    prefix: &mut Vec<u8>,
    Mode { threads, direct }: Mode,
    cancel: &AtomicBool,
    profile: &mut LoadProfile,
) -> Result<(Sha256, Pages)> {
    check_cancel(cancel)?;
    let parallel = threads > 1;
    let mut hash = Sha256::new();
    let mut pages = Vec::new();
    pages
        .try_reserve_exact(size.div_ceil(PAGE))
        .map_err(|e| e.to_string())?;
    // Only use storage that has already passed the admission and reservation
    // checks. Keep reads bounded even if the file grows after metadata().
    if direct && prefix.is_empty() && keep >= size && prefix.capacity() >= size {
        if threads >= 3 && size > BLOCK {
            let hash = pipeline(file, size, prefix, cancel, profile, &mut pages)?;
            return Ok((hash, pages));
        }
        let started = Instant::now();
        while prefix.len() < size {
            check_cancel(cancel)?;
            let count = BLOCK.min(size - prefix.len());
            match file.by_ref().take(count as u64).read_to_end(prefix) {
                Ok(n) if n == count => {}
                result => {
                    prefix.clear();
                    return Err(result
                        .err()
                        .map_or_else(|| "truncated checkpoint".into(), |e| e.to_string()));
                }
            }
        }
        profile.read = started.elapsed();
        profile.bytes_read = size as u64;
        let data = prefix.as_slice();
        if parallel && size > BLOCK {
            thread::scope(|scope| -> Result<()> {
                let worker = thread::Builder::new()
                    .name("ml2-pages".into())
                    .spawn_scoped(scope, || {
                        let started = Instant::now();
                        for block in data.chunks(BLOCK) {
                            check_cancel(cancel)?;
                            pages.extend(block.chunks(PAGE).map(digest));
                        }
                        Ok::<_, String>(started.elapsed())
                    })
                    .map_err(|e| e.to_string())?;
                let started = Instant::now();
                for block in data.chunks(BLOCK) {
                    check_cancel(cancel)?;
                    hash.update(block);
                }
                profile.file_hash = started.elapsed();
                profile.page_hash = worker
                    .join()
                    .map_err(|_| "page verifier panicked".to_string())??;
                Ok(())
            })?;
        } else {
            // Small models and single-thread configurations keep each
            // block warm for both digest passes.
            for block in data.chunks(BLOCK) {
                check_cancel(cancel)?;
                let started = Instant::now();
                hash.update(block);
                profile.file_hash += started.elapsed();
                let started = Instant::now();
                pages.extend(block.chunks(PAGE).map(digest));
                profile.page_hash += started.elapsed();
            }
        }
        return Ok((hash, pages));
    }

    let mut consume = |buf: &mut [u8]| -> Result<()> {
        check_cancel(cancel)?;
        let started = Instant::now();
        file.read_exact(buf).map_err(|e| e.to_string())?;
        profile.read += started.elapsed();
        profile.bytes_read += buf.len() as u64;
        let started = Instant::now();
        let n = buf.len().min(keep.saturating_sub(prefix.len()));
        prefix.extend_from_slice(&buf[..n]);
        profile.retention += started.elapsed();
        let started = Instant::now();
        hash.update(&*buf);
        profile.file_hash += started.elapsed();
        Ok(())
    };
    let mut buf = vec![0; BLOCK];
    if parallel && size > BLOCK {
        thread::scope(|scope| -> Result<()> {
            let (jobs, work) = sync_channel::<Vec<u8>>(1);
            let (recycle, free) = sync_channel(2);
            let output = &mut pages;
            let worker = thread::Builder::new()
                .name("ml2-pages".into())
                .spawn_scoped(scope, move || {
                    let mut elapsed = std::time::Duration::ZERO;
                    for block in work {
                        let started = Instant::now();
                        output.extend(block.chunks(PAGE).map(digest));
                        elapsed += started.elapsed();
                        if recycle.send(block).is_err() {
                            break;
                        }
                    }
                    elapsed
                })
                .map_err(|e| e.to_string())?;
            let mut spare = Some(vec![0; BLOCK]);
            for start in (0..size).step_by(BLOCK) {
                buf.truncate(size - start);
                consume(&mut buf)?;
                jobs.send(buf).map_err(|_| "page verification stopped")?;
                buf = match spare.take() {
                    Some(block) => block,
                    None => free.recv().map_err(|_| "page verification stopped")?,
                };
            }
            drop(jobs);
            profile.page_hash = worker
                .join()
                .map_err(|_| "page verifier panicked".to_string())?;
            Ok(())
        })?;
    } else {
        for start in (0..size).step_by(BLOCK) {
            buf.truncate(size - start);
            consume(&mut buf)?;
            let started = Instant::now();
            pages.extend(buf.chunks(PAGE).map(digest));
            profile.page_hash += started.elapsed();
        }
    }
    Ok((hash, pages))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn the_file_stays_cached_only_where_it_fits_beside_the_weights() {
        let head = crate::resources::WEIGHT_HEADROOM;
        assert_eq!(cached(100, None), 100);
        assert_eq!(cached(100, Some(head + 200)), 100);
        assert_eq!(cached(100, Some(head + 130)), 30);
        assert_eq!(cached(100, Some(head + 100)), 0);
        assert_eq!(cached(100, Some(0)), 0);
    }

    fn run(
        file: &mut impl Read,
        size: usize,
        keep: usize,
        prefix: &mut Vec<u8>,
        parallel: bool,
        direct: bool,
    ) -> Result<(Sha256, Pages)> {
        let mut profile = LoadProfile::default();
        let output = read_with_mode(
            file,
            size,
            keep,
            prefix,
            Mode {
                threads: if parallel { 2 } else { 1 },
                direct,
            },
            &AtomicBool::new(false),
            &mut profile,
        )?;
        assert_eq!(profile.bytes_read, size as u64);
        Ok(output)
    }

    #[cfg(unix)]
    #[test]
    fn blocks_on_several_threads_keep_file_and_page_order() {
        let path = std::env::temp_dir().join(format!("ml2-blocks-{}", std::process::id()));
        let cancel = AtomicBool::new(false);
        for size in [1, PAGE, BLOCK, 5 * BLOCK + 3 * PAGE + 17] {
            let data: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            let want: Pages = data.chunks(PAGE).map(digest).collect();
            for threads in [1, 3, 8] {
                let mut prefix = Vec::with_capacity(size);
                let mut profile = LoadProfile::default();
                let pages = read_blocks(
                    &file,
                    size,
                    size / 2,
                    &mut prefix,
                    threads,
                    &cancel,
                    &mut profile,
                )
                .unwrap();
                assert!(prefix == data && pages == want);
                assert_eq!(profile.bytes_read, size as u64);
            }
            let read = |size, capacity, stop| {
                let mut prefix = Vec::with_capacity(capacity);
                let cancel = AtomicBool::new(stop);
                let profile = &mut LoadProfile::default();
                let result = read_blocks(&file, size, size, &mut prefix, 3, &cancel, profile);
                assert!(prefix.is_empty());
                result.err().unwrap()
            };
            assert_eq!(read(size, size, true), "cancelled");
            read(size + 1, size + 1, false);
            read(size, 0, false);
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn cancellation_stops_direct_and_streaming_reads_between_blocks() {
        struct Cancelling<'a>(&'a AtomicBool);
        impl Read for Cancelling<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
                out.fill(1);
                Ok(out.len())
            }
        }
        for (direct, threads) in [(true, 2), (false, 2), (true, 3)] {
            let cancel = AtomicBool::new(false);
            let mut data = Vec::with_capacity(BLOCK * 3);
            let result = read_with_mode(
                &mut Cancelling(&cancel),
                BLOCK * 3,
                BLOCK * 3,
                &mut data,
                Mode { threads, direct },
                &cancel,
                &mut LoadProfile::default(),
            );
            assert_eq!(result.err().as_deref(), Some("cancelled"));
            assert_eq!(data.len(), if threads == 3 { 0 } else { BLOCK });
        }
    }
    #[test]
    fn pipeline_keeps_both_digest_orders_and_rejects_partial_reads() {
        let size = BLOCK * 4 + PAGE + 17;
        let data: Vec<_> = (0..=size).map(|i| (i / 139) as u8).collect();
        let mut prefix = Vec::with_capacity(size);
        let ptr = prefix.as_ptr();
        let mut profile = LoadProfile::default();
        let cancel = AtomicBool::new(false);
        let mut file = data.as_slice();
        let (hash, pages) = read_with_mode(
            &mut file,
            size,
            size,
            &mut prefix,
            Mode {
                threads: 3,
                direct: true,
            },
            &cancel,
            &mut profile,
        )
        .unwrap();
        assert_eq!(prefix.as_ptr(), ptr);
        assert_eq!(file, &data[size..]);
        assert_eq!(prefix, data[..size]);
        assert_eq!(profile.bytes_read, size as u64);
        assert_eq!(hash.finalize(), Sha256::digest(&data[..size]));
        assert_eq!(
            pages,
            data[..size].chunks(PAGE).map(digest).collect::<Vec<_>>()
        );
        prefix.clear();
        for cut in [0, BLOCK - 1, size - 1] {
            assert!(
                read_with_mode(
                    &mut &data[..cut],
                    size,
                    size,
                    &mut prefix,
                    Mode {
                        threads: 3,
                        direct: true
                    },
                    &cancel,
                    &mut LoadProfile::default()
                )
                .is_err()
            );
            assert!(prefix.is_empty());
        }
    }
    #[test]
    fn resident_read_reuses_allocation_and_respects_metadata_length() {
        let data: Vec<_> = (0..BLOCK * 2 + 31).map(|i| (i / 173) as u8).collect();
        for size in [0, PAGE - 1, PAGE, BLOCK + 1, data.len() - 1] {
            for parallel in [false, true] {
                let mut prefix = Vec::with_capacity(size);
                let ptr = prefix.as_ptr();
                let mut file = data.as_slice();
                let (hash, pages) =
                    run(&mut file, size, size, &mut prefix, parallel, true).unwrap();
                assert_eq!(prefix.as_ptr(), ptr);
                assert_eq!(prefix, data[..size]);
                assert_eq!(file, &data[size..]);
                assert_eq!(hash.finalize(), Sha256::digest(&data[..size]));
                assert_eq!(
                    pages,
                    data[..size].chunks(PAGE).map(digest).collect::<Vec<_>>()
                );
            }
        }
        let size = data.len() + 1;
        let mut prefix = Vec::with_capacity(size);
        assert!(run(&mut data.as_slice(), size, size, &mut prefix, true, true).is_err());
        assert!(prefix.is_empty());
    }

    #[test]
    fn buffered_and_direct_reads_retain_identical_verified_data() {
        let data: Vec<_> = (0..2 * BLOCK + 53).map(|i| (i / 79) as u8).collect();
        for parallel in [false, true] {
            let size = data.len() - 1;
            let run = |direct| {
                let mut prefix = Vec::with_capacity(size);
                let original = prefix.as_ptr();
                let mut file = data.as_slice();
                let (hash, pages) =
                    run(&mut file, size, size, &mut prefix, parallel, direct).unwrap();
                assert_eq!(prefix.as_ptr(), original);
                assert_eq!(prefix, data[..size]);
                assert_eq!(file, &data[size..]);
                (hash.finalize(), pages)
            };
            assert_eq!(run(false), run(true));
        }
    }

    #[test]
    fn ordered_pages_and_short_reads() {
        let data: Vec<_> = (0..BLOCK * 3 + 123).map(|i| (i / 191) as u8).collect();
        for parallel in [false, true] {
            let mut prefix = Vec::new();
            let (hash, pages) = run(
                &mut data.as_slice(),
                data.len(),
                BLOCK + 1,
                &mut prefix,
                parallel,
                false,
            )
            .unwrap();
            assert_eq!(prefix, data[..BLOCK + 1]);
            assert_eq!(hash.finalize(), Sha256::digest(&data));
            assert_eq!(pages, data.chunks(PAGE).map(digest).collect::<Vec<_>>());
            assert!(
                run(
                    &mut data.as_slice(),
                    data.len() + 1,
                    0,
                    &mut Vec::new(),
                    parallel,
                    false
                )
                .is_err()
            );
        }
    }
}
