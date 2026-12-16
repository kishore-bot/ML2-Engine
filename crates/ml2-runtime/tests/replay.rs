use ml2_runtime::{Config, Error, Input, Session};
use std::sync::atomic::AtomicBool;

#[test]
#[ignore = "requires ML2_SMOL"]
fn teacher_changes_history_and_invalid_inputs_do_not_poison_session() {
    let mut s = Session::open(
        std::env::var_os("ML2_SMOL").unwrap(),
        Config {
            threads: 2,
            context: 256,
            ..Config::default()
        },
    )
    .unwrap();
    let text = Input::Completion("The board voted to");
    let cancel = AtomicBool::new(false);
    let mut original = Vec::new();
    s.replay(text, 2, &[], &cancel, |p, _| {
        original.push((p.best, p.second, p.hash));
        true
    })
    .unwrap();
    assert_eq!(original.len(), 2);
    let teacher = [original[0].1, original[1].0];
    let mut changed = vec![];
    s.replay(text, 2, &teacher, &cancel, |p, x| {
        assert_eq!(x[teacher[p.index]], p.forced_score);
        changed.push(p.hash);
        true
    })
    .unwrap();
    assert_eq!(changed[0], original[0].2);
    assert_ne!(changed[1], original[1].2);
    assert!(matches!(
        s.replay(text, 1, &[usize::MAX], &cancel, |_, _| panic!()),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        s.replay(text, 2, &[], &cancel, |_, _| false),
        Err(Error::Cancelled)
    ));
    s.replay(text, 2, &[], &cancel, |p, _| {
        assert_eq!(p.hash, original[p.index].2);
        true
    })
    .unwrap();
}

#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "requires ML2_LFM and an AVX2/FMA CPU"]
fn lfm_repack_matches_reference_at_the_first_memo_disagreement() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return;
    }
    let mut session = Session::open(
        std::env::var_os("ML2_LFM").unwrap(),
        Config {
            threads: 2,
            context: 256,
            ..Config::default()
        },
    )
    .unwrap();
    session.set_ggml_repack(true).unwrap();
    let memo = "The new library was originally scheduled to open on 3 May. Delivery delays for the shelves forced a change. The committee approved 17 May as the new opening date. The library will lend 24 laptops to students.";
    let mut choices = Vec::new();
    session
        .replay(
            Input::Completion(memo),
            11,
            &[],
            &AtomicBool::new(false),
            |p, _| {
                choices.push((p.best, p.second));
                true
            },
        )
        .unwrap();
    assert_eq!(choices.get(10), Some(&(3910, 9108)));
}
