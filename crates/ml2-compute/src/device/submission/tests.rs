use super::*;
use crate::device::DeviceInfo;
use std::cell::{Cell, RefCell};

#[derive(Default)]
struct Fake {
    fail: Option<Stage>,
    calls: RefCell<Vec<&'static str>>,
    packet: Cell<[u32; 4]>,
    result: Cell<[u32; 4]>,
    corrupt: Option<usize>,
    duplicate_id: bool,
    duplicate_address: bool,
    clear_flags: u32,
    chip: Option<u32>,
}

impl Fake {
    fn event(&self, event: &'static str) {
        self.calls.borrow_mut().push(event);
    }
    fn verify(&self, stage: Stage) -> Result<()> {
        if self.fail == Some(stage) {
            Err(error(stage, 13))
        } else {
            Ok(())
        }
    }
}

impl Driver for Fake {
    type Map = u32;
    fn identity(&self) -> Identity {
        self.event("identity");
        Identity {
            info: Ok(DeviceInfo {
                device_id: 1,
                chip_id: if self.fail == Some(Stage::Identity) {
                    0x4407_0031
                } else {
                    self.chip.unwrap_or(ADRENO_810)
                },
            }),
            compatibility: Ok([3, 14, 3, 1]),
        }
    }
    fn page(&self) -> u64 {
        16384
    }
    fn allocate(&self, flags: u32, _size: u64) -> Result<Allocation> {
        let id = if flags == 0 {
            self.event("data");
            1
        } else {
            self.event("ib");
            self.verify(Stage::Allocate)?;
            assert_eq!(flags, READ_ONLY);
            2
        };
        Ok(Allocation {
            id: if self.duplicate_id { 1 } else { id },
            flags,
            size: self.page(),
            map_size: 2 * self.page(),
            gpu: 0x12_0000_0000
                + (if self.duplicate_address {
                    1
                } else {
                    u64::from(id)
                }) * 0x10000,
            ..Default::default()
        })
    }
    fn map(&self, a: Allocation, offset: i64) -> Result<u32> {
        assert_eq!(offset, 16384 * i64::from(a.id));
        self.event("map");
        if a.id == 2 {
            self.verify(Stage::Map)?;
        }
        Ok(a.id)
    }
    fn write(&self, map: &mut u32, words: &[u32]) {
        let words: [u32; 4] = words.try_into().unwrap();
        match map {
            1 => self.result.set(words),
            2 => self.packet.set(words),
            _ => panic!("invalid map"),
        }
    }
    fn read(&self, map: &u32, words: &mut [u32]) {
        self.event("read");
        assert_eq!(*map, 1);
        words.copy_from_slice(&self.result.get());
    }
    fn create(&self) -> Result<(u32, u32)> {
        self.event("create");
        self.verify(Stage::Context)?;
        Ok((7, CONTEXT_FLAGS & !self.clear_flags))
    }
    fn submit(&self, context: u32, ib: Allocation, out: Allocation, bytes: u64) -> Result<u32> {
        assert_eq!(bytes, 16);
        self.event("submit");
        assert_eq!((context, ib.id, out.id), (7, 2, 1));
        let [head, lo, hi, value] = self.packet.get();
        assert_eq!(head >> 28, 7);
        assert_eq!((head >> 16) & 127, 0x3d);
        assert_eq!(head & 0x3fff, 3);
        assert_eq!((head & 0xffff).count_ones() % 2, 1);
        assert_eq!(((head >> 16) & 0xff).count_ones() % 2, 1);
        assert_eq!((u64::from(hi) << 32) | u64::from(lo), out.gpu + 4);
        assert_ne!(value, self.result.get()[1]);
        self.verify(Stage::Submit)?;
        Ok(11)
    }
    fn wait(&self, ctx: u32, ts: u32, ms: u32) -> Result<()> {
        self.event("wait");
        assert_eq!((ctx, ts, ms), (7, 11, 2000));
        if self.fail == Some(Stage::Wait) {
            return Err(error(Stage::Wait, 110));
        }
        let mut words = self.result.get();
        words[1] = self.packet.get()[3];
        if let Some(i) = self.corrupt {
            words[i] ^= 1;
        }
        self.result.set(words);
        Ok(())
    }
    fn destroy(&self, ctx: u32) -> Result<()> {
        self.event("destroy");
        assert_eq!(ctx, 7);
        self.verify(Stage::Cleanup)
    }
    fn unmap(&self, map: u32) -> Result<()> {
        self.event(if map == 2 { "unmap_ib" } else { "unmap_data" });
        Ok(())
    }
    fn free(&self, id: u32) -> Result<()> {
        self.event(if id == 2 { "free_ib" } else { "free_data" });
        Ok(())
    }
}

#[test]
fn overlapping_allocations_never_reach_the_second_map() {
    for duplicate_id in [false, true] {
        let fake = Fake {
            duplicate_id,
            duplicate_address: !duplicate_id,
            ..Default::default()
        };
        assert_eq!(run(&fake, None), Err(error(Stage::Allocate, 0)));
        let calls = fake.calls.borrow();
        assert_eq!(calls.iter().filter(|s| **s == "map").count(), 1);
        assert_eq!(calls.iter().filter(|s| **s == "free_data").count(), 1);
        assert_eq!(calls.contains(&"free_ib"), !duplicate_id);
        assert!(!calls.contains(&"create"));
    }
}

#[test]
fn missing_context_flags_detach_before_submission() {
    for clear_flags in [2, 16, 64] {
        let fake = Fake {
            clear_flags,
            ..Default::default()
        };
        assert_eq!(run(&fake, None), Err(error(Stage::Context, 0)));
        assert!(!fake.calls.borrow().contains(&"submit"));
        assert!(fake.calls.borrow().contains(&"destroy"));
    }
}

#[test]
fn submission_orders_visibility_and_release() {
    let d = Fake::default();
    assert_eq!(
        run(&d, None),
        Ok(Submission {
            chip_id: ADRENO_810,
            timestamp: 11
        })
    );
    assert_eq!(
        *d.calls.borrow(),
        [
            "identity",
            "data",
            "map",
            "ib",
            "map",
            "create",
            "submit",
            "wait",
            "read",
            "destroy",
            "unmap_ib",
            "free_ib",
            "unmap_data",
            "free_data"
        ]
    );
}

#[test]
fn an_unknown_chip_never_gets_past_its_identity() {
    let fake = |chip| Fake {
        chip: Some(chip),
        ..Default::default()
    };
    for chip in [ADRENO_732, ADRENO_810] {
        assert_eq!(run(&fake(chip), None).map(|s| s.chip_id), Ok(chip));
    }
    for (chip, kernel) in [
        (ADRENO_732 + 1, None),
        (ADRENO_810 + 1, None),
        // Adreno X1-45, the next ID in Mesa's table.
        (0x4303_0c00, Some(ShaderCheck::Vector)),
        // Adreno X2-85 is last. Adreno 702, an A6xx design, and 725, which needs more state.
        (0x0700_0200, None),
        (0x0703_0002, None),
        (0x4407_0031, Some(ShaderCheck::Attention)),
    ] {
        let d = fake(chip);
        assert_eq!(run(&d, kernel), Err(error(Stage::Identity, 0)));
        assert_eq!(*d.calls.borrow(), ["identity"]);
    }
}

#[test]
fn a_known_chip_picks_its_generation_and_needs_the_known_driver() {
    let identity = |chip_id, compatibility| Identity {
        info: Ok(DeviceInfo {
            device_id: 1,
            chip_id,
        }),
        compatibility,
    };
    let refused = |errno| Err(error(Stage::Identity, errno));
    for (chip, generation) in [
        (ADRENO_732, Generation::A7xx),
        (ADRENO_810, Generation::A8xx),
        (0x0701_0000, Generation::A7xx),
        (0x4305_1401, Generation::A7xx),
        (0x4305_1701, Generation::A7xx),
        (0x4403_0000, Generation::A8xx),
        (0x4405_0001, Generation::A8xx),
    ] {
        assert_eq!(
            admit(identity(chip, Ok([3, 14, 3, 1]))),
            Ok((chip, generation))
        );
        assert_eq!(admit(identity(chip, Ok([3, 15, 3, 1]))), refused(0));
        assert_eq!(admit(identity(chip, Err(13))), refused(13));
    }
}

#[test]
fn rejects_malformed_allocations_and_cached_mappings() {
    let base = Fake::default().allocate(0, 16384).unwrap();
    for a in [
        Allocation { id: 0, ..base },
        Allocation { gpu: 0, ..base },
        Allocation {
            gpu: u64::MAX - 16383,
            ..base
        },
        Allocation { gpu: 1, ..base },
        Allocation { size: 0, ..base },
        Allocation {
            map_size: 8,
            ..base
        },
        Allocation {
            flags: 3 << 26,
            ..base
        },
        Allocation {
            flags: 1 << 28,
            ..base
        },
        Allocation {
            flags: READ_ONLY,
            ..base
        },
    ] {
        assert_eq!(a.offset(16384, 0, 16384), Err(error(Stage::Allocate, 0)));
    }
    for p in [4096, 16384, 65536] {
        assert_eq!(
            Allocation {
                size: p,
                map_size: p,
                ..base
            }
            .offset(p, 0, p),
            Ok(p as i64)
        );
    }
}

#[test]
fn larger_allocations_still_require_exact_size_and_guard_footprint() {
    let page = 16384;
    let size = 256 * 1024;
    let valid = Allocation {
        size,
        map_size: size + page,
        ..Fake::default().allocate(0, page).unwrap()
    };
    assert_eq!(valid.offset(page, 0, size), Ok(page as i64));
    assert!(valid.offset(page, 0, page).is_err());
    assert!(valid.offset(page, READ_ONLY, size).is_err());
    for size in [page + 1, 561 * 1024 * 1024] {
        let invalid = Allocation {
            size,
            map_size: size,
            ..valid
        };
        assert!(invalid.offset(page, 0, size).is_err());
    }
}

#[test]
fn every_result_word_is_checked() {
    for i in 0..4 {
        let fake = Fake {
            corrupt: Some(i),
            ..Default::default()
        };
        assert_eq!(run(&fake, None), Err(error(Stage::Readback, 0)));
        assert_eq!(fake.calls.borrow().last(), Some(&"free_data"));
    }
}

#[test]
fn failures_never_replay_or_publish_and_release_acquired_resources() {
    use Stage::*;
    for stage in [Identity, Allocate, Map, Context, Submit, Wait, Cleanup] {
        let d = Fake {
            fail: Some(stage),
            ..Default::default()
        };
        let err = run(&d, None).unwrap_err();
        assert_eq!(err.stage, stage);
        let calls = d.calls.borrow();
        if stage == Identity {
            assert_eq!(*calls, ["identity"]);
            continue;
        }
        assert!(calls.ends_with(&["unmap_data", "free_data"]));
        assert_eq!(calls.contains(&"free_ib"), stage != Allocate);
        assert_eq!(
            calls.contains(&"unmap_ib"),
            !matches!(stage, Allocate | Map)
        );
        assert_eq!(calls.contains(&"read"), stage == Cleanup);
        assert_eq!(
            calls.iter().filter(|s| **s == "submit").count(),
            usize::from(matches!(stage, Submit | Wait | Cleanup))
        );
        if matches!(stage, Submit | Wait) {
            assert!(calls.ends_with(&[
                "destroy",
                "unmap_ib",
                "free_ib",
                "unmap_data",
                "free_data"
            ]));
        }
        if stage == Wait {
            assert_eq!(err.errno, 110);
        }
    }
}

#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
#[test]
fn unsupported_hosts_cannot_report_success() {
    assert_eq!(
        crate::device::check_submission(),
        Err(error(Stage::UnsupportedPlatform, 0))
    );
}
