//! The fastest shares of the GPU in a small file, so that only the first start
//! on a device has to look for them. It holds nothing about texts or models but
//! their size. Without a folder that can be written, every start looks again.
//!
//! A second file exists while an untested chip runs its first jobs. If it is
//! still there at the next start, the app or the device did not survive them,
//! and the GPU stays off. It also stays after a wrong result.
use super::choice::{Choice, Peak};
use ml_tensor::gguf::Span;
use std::{env, fs, io, path::PathBuf, time::Duration};

/// Then a start looks again, in case the first was disturbed or the system has
/// changed.
const MAX_AGE: Duration = Duration::from_secs(7 * 24 * 3600);

/// Raise it with every change of the GPU programs or the shares. What an older
/// program did or how fast it was says nothing about the new one.
const PROGRAMS: u32 = 2;

/// For the layers, for the first pass over the output matrix, and the threads that
/// replies do without.
type Peaks = [Option<Peak>; 3];

pub(super) struct Saved {
    path: PathBuf,
    peaks: Peaks,
    /// The second file, for all models of this version.
    risk: PathBuf,
    guarded: bool,
}

impl Saved {
    /// For a model with the matrices `spans`, in the folder `ML2_ROUTE_CACHE`
    /// or else the cache folder of the app.
    pub(super) fn new(spans: &[Span]) -> Self {
        let dir = env::var_os("ML2_ROUTE_CACHE")
            .filter(|v| !v.is_empty())
            .map_or_else(env::temp_dir, PathBuf::from);
        let bytes: usize = spans.iter().map(|s| s.rows * s.stride).sum();
        let kind = spans.iter().max_by_key(|s| s.rows * s.stride);
        let kind = kind.map_or(String::new(), |s| format!("{:?}", s.kind));
        let version = env!("CARGO_PKG_VERSION");
        Self {
            path: dir.join(format!("ml2-gpu-{version}-{PROGRAMS}-{kind}-{bytes}")),
            peaks: Peaks::default(),
            risk: dir.join(format!("ml2-gpu-{version}-{PROGRAMS}-off")),
            guarded: false,
        }
    }

    /// Risky jobs of the layers (0) or the output matrix (1) follow. True if
    /// they are the first ones, and false if they have worked here before.
    pub(super) fn guard(&mut self, part: usize) -> bool {
        if self.guarded || self.peaks[part].is_some_and(|p| p.share > 0) {
            return false;
        }
        let _ = self.mark();
        self.guarded = true;
        true
    }

    /// Reaches the storage before the jobs start, in case the device restarts.
    fn mark(&self) -> io::Result<()> {
        fs::File::create(&self.risk)?.sync_all()?;
        let dir = self.risk.parent().ok_or(io::ErrorKind::NotFound)?;
        fs::File::open(dir)?.sync_all()
    }

    /// The jobs are over, and the GPU can still be used or not.
    pub(super) fn settle(&mut self, usable: bool, wrong: bool) {
        if wrong && !self.guarded {
            let _ = self.mark();
        } else if usable && self.guarded {
            let _ = fs::remove_file(&self.risk);
        }
        self.guarded = false;
    }

    pub(super) fn load(&mut self, layers: &mut Choice, head: &mut Choice, less: &mut Choice) {
        if self.risk.exists() {
            layers.turn_off();
            head.turn_off();
        }
        self.peaks = self.read().unwrap_or_default();
        for (choice, peak) in [layers, head, less].into_iter().zip(self.peaks) {
            if let Some(peak) = peak {
                choice.resume(peak);
            }
        }
    }

    fn read(&self) -> Option<Peaks> {
        let changed = fs::metadata(&self.path).ok()?.modified().ok()?;
        if changed.elapsed().ok()? > MAX_AGE {
            return None;
        }
        parse(&fs::read_to_string(&self.path).ok()?)
    }

    /// Write the file if a trial found something new.
    pub(super) fn update(&mut self, layers: &Choice, head: &Choice, less: &Choice) {
        let peaks = [layers.peak(), head.peak(), less.peak()];
        if peaks == self.peaks {
            return;
        }
        self.peaks = peaks;
        // Another process may read or write it now, so it appears as a whole.
        let new = self.path.with_extension(std::process::id().to_string());
        let done = fs::write(&new, text(&peaks)).and_then(|()| fs::rename(&new, &self.path));
        if done.is_err() {
            let _ = fs::remove_file(new);
        }
    }
}

fn text(peaks: &Peaks) -> String {
    let line = |peak: &Option<Peak>| match peak {
        Some(p) => format!("{} {} {}\n", p.share, p.time, p.threads),
        None => "-\n".into(),
    };
    peaks.iter().map(line).collect()
}

fn parse(text: &str) -> Option<Peaks> {
    let mut lines = text.lines();
    let mut peaks = Peaks::default();
    for peak in &mut peaks {
        let line = lines.next()?;
        if line == "-" {
            continue;
        }
        let mut words = line.split(' ');
        let share = words.next()?.parse().ok()?;
        let time = words.next()?.parse().ok()?;
        let threads = words.next()?.parse().ok()?;
        if !(0. ..10.).contains(&time) {
            return None;
        }
        *peak = Some(Peak {
            share,
            time,
            threads,
        });
    }
    Some(peaks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choice() -> Choice {
        Choice::new(&[35, 70])
    }

    fn saved(path: &std::path::Path) -> Saved {
        Saved {
            path: path.into(),
            peaks: Peaks::default(),
            risk: path.with_extension("off"),
            guarded: false,
        }
    }

    #[test]
    fn the_gpu_stays_off_after_first_jobs_that_did_not_end_well() {
        let path = env::temp_dir().join(format!("ml2-risk-{}", std::process::id()));
        let off = || {
            let (mut layers, mut head) = (choice(), choice());
            saved(&path).load(&mut layers, &mut head, &mut choice());
            layers.is_off() && head.is_off()
        };
        let mut session = saved(&path);
        assert!(session.guard(0));
        // Another start at this point follows a crash.
        assert!(off());
        session.settle(true, false);
        assert!(!off());
        // A timeout during the first jobs, and one much later.
        assert!(session.guard(1));
        session.settle(false, false);
        assert!(off());
        fs::remove_file(path.with_extension("off")).unwrap();
        session.settle(false, false);
        assert!(!off());
        // Known to work, then wrong all the same.
        session.peaks[0] = Some(Peak {
            share: 70,
            time: 0.01,
            threads: 5,
        });
        assert!(!session.guard(0));
        session.settle(false, true);
        assert!(off());
        fs::remove_file(path.with_extension("off")).unwrap();
    }

    #[test]
    fn a_file_gives_back_what_was_written_and_nothing_else() {
        let peak = Peak {
            share: 70,
            time: 0.010_3,
            threads: 5,
        };
        for peaks in [[Some(peak), None, None], [Some(peak); 3], [None; 3]] {
            assert_eq!(parse(&text(&peaks)), Some(peaks));
        }
        for bad in [
            "",
            "70 0.01 5\n-",
            "70 NaN 5\n-\n-",
            "70 -1 5\n-\n-",
            "x\n-\n-",
            "70\n-\n-",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn old_and_broken_files_are_ignored() {
        let path = env::temp_dir().join(format!("ml2-saved-{}", std::process::id()));
        let load = || {
            let (mut layers, mut head) = (choice(), choice());
            saved(&path).load(&mut layers, &mut head, &mut choice());
            (layers.kept(), head.is_off())
        };
        assert_eq!(load(), (0, false));
        fs::write(&path, "70 0.01 5\n0 0 5\n-\n").unwrap();
        assert_eq!(load(), (70, true));
        let file = fs::File::options().write(true).open(&path).unwrap();
        let old = std::time::SystemTime::now() - MAX_AGE - Duration::from_secs(60);
        file.set_modified(old).unwrap();
        assert_eq!(load(), (0, false));
        fs::write(&path, [0xff; 20]).unwrap();
        assert_eq!(load(), (0, false));
        fs::remove_file(path).unwrap();
    }
}
