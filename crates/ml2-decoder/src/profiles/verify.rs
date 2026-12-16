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
    parallel: bool,
    cancel: &AtomicBool,
    profile: &mut LoadProfile,
) -> Result<(Sha256, Pages)> {
    read_with_mode(
        file,
        size,
        keep,
        prefix,
        Mode {
            parallel,
            direct: !crate::ablation::disabled("resident"),
        },
        cancel,
        profile,
    )
}

struct Mode {
    parallel: bool,
    direct: bool,
}

fn read_with_mode(
    file: &mut impl Read,
    size: usize,
    keep: usize,
    prefix: &mut Vec<u8>,
    Mode { parallel, direct }: Mode,
    cancel: &AtomicBool,
    profile: &mut LoadProfile,
) -> Result<(Sha256, Pages)> {
    check_cancel(cancel)?;
    let mut hash = Sha256::new();
    let mut pages = Vec::new();
    pages
        .try_reserve_exact(size.div_ceil(PAGE))
        .map_err(|e| e.to_string())?;
    // Only use storage that has already passed the admission and reservation
    // checks. Keep reads bounded even if the file grows after metadata().
    if direct && prefix.is_empty() && keep >= size && prefix.capacity() >= size {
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
            Mode { parallel, direct },
            &AtomicBool::new(false),
            &mut profile,
        )?;
        assert_eq!(profile.bytes_read, size as u64);
        Ok(output)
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
        for direct in [true, false] {
            let cancel = AtomicBool::new(false);
            let mut data = Vec::with_capacity(BLOCK * 3);
            let result = read_with_mode(
                &mut Cancelling(&cancel),
                BLOCK * 3,
                BLOCK * 3,
                &mut data,
                Mode {
                    parallel: true,
                    direct,
                },
                &cancel,
                &mut LoadProfile::default(),
            );
            assert_eq!(result.err().as_deref(), Some("cancelled"));
            assert_eq!(data.len(), BLOCK);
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
