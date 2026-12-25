//! Give back the physical pages of a buffer that stays allocated.

/// OS page size in bytes.
pub fn page_size() -> Option<usize> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(page).ok().filter(|p| p.is_power_of_two())
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        None
    }
}

/// Return the whole pages inside `data` to the system. They read as zero
/// afterwards. Bytes that share a page with other data keep their value.
/// Returns the bytes given back, 0 where the platform cannot do it.
///
/// Only for buffers from the global allocator, which are private memory.
pub fn return_pages(data: &mut [u8]) -> usize {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let Some(page) = page_size() else {
            return 0;
        };
        let start = data.as_ptr() as usize;
        let skip = start.next_multiple_of(page) - start;
        let Some(inside) = data.get_mut(skip..) else {
            return 0;
        };
        let len = inside.len() & !(page - 1);
        if len == 0 {
            return 0;
        }
        // SAFETY: the page-aligned range lies inside an exclusive borrow of
        // private anonymous memory, where this only replaces bytes by zeros.
        let result = unsafe { libc::madvise(inside.as_mut_ptr().cast(), len, libc::MADV_DONTNEED) };
        if result == 0 { len } else { 0 }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = data;
        0
    }
}

/// Let the system drop its cached copy of `len` bytes of `file` at `offset`.
/// Only advice: the file and later reads are unaffected.
#[cfg(unix)]
pub fn drop_cached(file: &std::fs::File, offset: usize, len: usize) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let (Ok(offset), Ok(len)) = (offset.try_into(), len.try_into()) {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for the whole call, which touches no
        // memory of this process.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = (file, offset, len);
}

#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
mod tests {
    use super::*;

    #[test]
    fn only_whole_pages_inside_the_slice_are_cleared() {
        let mut data = vec![7u8; 1 << 20];
        let freed = return_pages(&mut data[100..900_001]);
        assert!(freed > 700_000 && freed < 899_901);
        assert!(data[..100].iter().chain(&data[900_001..]).all(|&b| b == 7));
        assert_eq!(data.iter().filter(|&&b| b == 0).count(), freed);
        assert_eq!(return_pages(&mut data[1..100]), 0);
        assert_eq!(return_pages(&mut []), 0);
    }
}
