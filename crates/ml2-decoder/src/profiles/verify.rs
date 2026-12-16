//! Verify the file and derive page digests from exactly the same bytes.
//! Fully resident weights are read directly into their final allocation.
//! Streaming models keep only the header and use two rotating blocks.
use super::{
    Result,
    stream::{PAGE, digest},
};
use sha2::{Digest, Sha256};
use std::{io::Read, sync::mpsc::sync_channel, thread};
const BLOCK: usize = 1 << 20;
type Pages = Vec<[u8; 32]>;

pub(super) fn read(
    file: &mut impl Read,
    size: usize,
    keep: usize,
    prefix: &mut Vec<u8>,
    parallel: bool,
) -> Result<(Sha256, Pages)> {
    read_with_mode(
        file,
        size,
        keep,
        prefix,
        parallel,
        !crate::ablation::disabled("resident"),
    )
}

fn read_with_mode(
    file: &mut impl Read,
    size: usize,
    keep: usize,
    prefix: &mut Vec<u8>,
    parallel: bool,
    direct: bool,
) -> Result<(Sha256, Pages)> {
    let mut hash = Sha256::new();
    let mut pages = Vec::new();
    pages
        .try_reserve_exact(size.div_ceil(PAGE))
        .map_err(|e| e.to_string())?;
    // Only use storage that has already passed the admission and reservation
    // checks. Keep reads bounded even if the file grows after metadata().
    if direct && prefix.is_empty() && keep >= size && prefix.capacity() >= size {
        match file.take(size as u64).read_to_end(prefix) {
            Ok(n) if n == size => {}
            result => {
                prefix.clear();
                return Err(result
                    .err()
                    .map_or_else(|| "truncated checkpoint".into(), |e| e.to_string()));
            }
        }
        let data = prefix.as_slice();
        let index = || pages.extend(data.chunks(PAGE).map(digest));
        if parallel && size > BLOCK {
            thread::scope(|scope| {
                let worker = thread::Builder::new()
                    .name("ml2-pages".into())
                    .spawn_scoped(scope, index)
                    .map_err(|e| e.to_string())?;
                hash.update(data);
                worker
                    .join()
                    .map_err(|_| "page verifier panicked".to_string())
            })?;
        } else {
            // Small models and single-thread configurations keep each
            // block warm for both digest passes.
            for block in data.chunks(BLOCK) {
                hash.update(block);
                pages.extend(block.chunks(PAGE).map(digest));
            }
        }
        return Ok((hash, pages));
    }

    let mut consume = |buf: &mut [u8]| -> Result<()> {
        file.read_exact(buf).map_err(|e| e.to_string())?;
        let n = buf.len().min(keep.saturating_sub(prefix.len()));
        prefix.extend_from_slice(&buf[..n]);
        hash.update(&*buf);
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
                    for block in work {
                        output.extend(block.chunks(PAGE).map(digest));
                        if recycle.send(block).is_err() {
                            break;
                        }
                    }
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
            worker
                .join()
                .map_err(|_| "page verifier panicked".to_string())
        })?;
    } else {
        for start in (0..size).step_by(BLOCK) {
            buf.truncate(size - start);
            consume(&mut buf)?;
            pages.extend(buf.chunks(PAGE).map(digest));
        }
    }
    Ok((hash, pages))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resident_read_reuses_allocation_and_respects_metadata_length() {
        let data: Vec<_> = (0..BLOCK * 2 + 31).map(|i| (i / 173) as u8).collect();
        for size in [0, PAGE - 1, PAGE, BLOCK + 1, data.len() - 1] {
            for parallel in [false, true] {
                let mut prefix = Vec::with_capacity(size);
                let ptr = prefix.as_ptr();
                let mut file = data.as_slice();
                let (hash, pages) =
                    read_with_mode(&mut file, size, size, &mut prefix, parallel, true).unwrap();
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
        assert!(read_with_mode(&mut data.as_slice(), size, size, &mut prefix, true, true).is_err());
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
                    read_with_mode(&mut file, size, size, &mut prefix, parallel, direct).unwrap();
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
            let (hash, pages) = read(
                &mut data.as_slice(),
                data.len(),
                BLOCK + 1,
                &mut prefix,
                parallel,
            )
            .unwrap();
            assert_eq!(prefix, data[..BLOCK + 1]);
            assert_eq!(hash.finalize(), Sha256::digest(&data));
            assert_eq!(pages, data.chunks(PAGE).map(digest).collect::<Vec<_>>());
            assert!(
                read(
                    &mut data.as_slice(),
                    data.len() + 1,
                    0,
                    &mut Vec::new(),
                    parallel
                )
                .is_err()
            );
        }
    }
}
