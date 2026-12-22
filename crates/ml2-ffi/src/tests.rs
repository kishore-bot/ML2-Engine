use super::*;
use std::time::{Duration, Instant};

fn options() -> Options {
    Options {
        size: size_of::<Options>() as u32,
        version: 1,
        context: 512,
        threads: 2,
        batch: 16,
    }
}
fn open(path: &str) -> u64 {
    let mut h = 0;
    assert_eq!(
        unsafe { ml2_open_v1(&options(), path.as_ptr(), path.len() as u32, &mut h) },
        OK
    );
    assert_ne!(h, 0);
    h
}
fn next(h: u64) -> Event {
    let until = Instant::now() + Duration::from_secs(60);
    let mut event = Event::new(0, 0, &[]);
    loop {
        match unsafe { ml2_poll_v1(h, &mut event) } {
            OK => return event,
            AGAIN if Instant::now() < until => std::thread::sleep(Duration::from_millis(2)),
            status => panic!("unexpected poll status {status}"),
        }
    }
}
fn submit(h: u64, id: u64, text: &[u8], limit: u32) -> i32 {
    let request = Request {
        size: size_of::<Request>() as u32,
        version: 1,
        mode: 0,
        limit,
        request_id: id,
    };
    unsafe { ml2_submit_v1(h, &request, text.as_ptr(), text.len() as u32) }
}

#[test]
fn c_layout_and_validation() {
    assert_eq!(
        (
            size_of::<Options>(),
            size_of::<Request>(),
            size_of::<Event>()
        ),
        (20, 24, 4152)
    );
    assert_eq!(std::mem::offset_of!(Event, bytes), 56);
    let mut bad = options();
    let mut h = 123;
    bad.batch = 129;
    assert_eq!(
        unsafe { ml2_open_v1(&bad, b"x".as_ptr(), 1, &mut h) },
        INVALID
    );
    bad = options();
    bad.size -= 1;
    assert_eq!(
        unsafe { ml2_open_v1(&bad, b"x".as_ptr(), 1, &mut h) },
        INVALID
    );
    assert_eq!(h, 0);
    bad = options();
    bad.version = 2;
    assert_eq!(
        unsafe { ml2_open_v1(&bad, b"x".as_ptr(), 1, &mut h) },
        INVALID
    );
    assert_eq!(
        unsafe { ml2_open_v1(&options(), [255].as_ptr(), 1, &mut h) },
        INVALID
    );
    assert_eq!(unsafe { ml2_poll_v1(0, std::ptr::null_mut()) }, INVALID);
    assert_eq!(boundary(|| panic!("contained test panic")), INTERNAL);
}

#[test]
fn wait_event_returns_queued_failure_and_validates_arguments() {
    let h = open("missing-ml2-ffi-fixture.gguf");
    let mut event = Event::new(0, 0, &[]);
    assert_eq!(
        unsafe { ml2_wait_event_v1(h, 0, std::ptr::null_mut()) },
        INVALID
    );
    let mut bad = Event::new(0, 0, &[]);
    bad.version = 9;
    assert_eq!(unsafe { ml2_wait_event_v1(h, 0, &mut bad) }, INVALID);
    assert_eq!(unsafe { ml2_wait_event_v1(0, 0, &mut event) }, CLOSED);

    // The failed load is already queued, so the wait returns it without sleeping.
    let start = Instant::now();
    assert_eq!(unsafe { ml2_wait_event_v1(h, 60_000, &mut event) }, OK);
    assert_eq!((event.kind, event.request_id), (ERROR, 0));
    assert!(start.elapsed() < Duration::from_secs(30));
    // After the terminal event, a failed session reports CLOSED, not a timeout.
    assert_eq!(unsafe { ml2_wait_event_v1(h, 60_000, &mut event) }, CLOSED);
    assert_eq!(ml2_close_v1(h), OK);
}

#[test]
fn failed_open_and_stale_handle() {
    let h = open("missing-ml2-ffi-fixture.gguf");
    assert_eq!(submit(h, 1, &[255], 2), INVALID);
    assert_eq!(submit(h, 1, b"a", 512), INVALID);
    let mut bad = Event::new(0, 0, &[]);
    bad.version = 9;
    assert_eq!(unsafe { ml2_poll_v1(h, &mut bad) }, INVALID);
    let error = next(h);
    assert_eq!((error.kind, error.request_id), (ERROR, 0));
    assert!(error.length > 0);
    assert_eq!(submit(h, 1, b"a", 2), CLOSED);
    assert_eq!(ml2_close_v1(h), OK);
    assert_eq!(ml2_close_v1(h), CLOSED);
    assert_eq!(ml2_trim_v1(h), CLOSED);
    let retry = open("missing-ml2-ffi-fixture.gguf");
    assert_ne!(retry, h);
    assert_eq!(ml2_cancel_v1(retry, 0), OK);
    assert_eq!(next(retry).kind, CANCELLED);
    assert_eq!(ml2_close_v1(retry), OK);
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn cancel_loading_and_streaming_then_recover_from_invalid_prompt() {
    let path = std::env::var("ML2_SMOL").unwrap();
    let loading = open(&path);
    assert_eq!(ml2_cancel_v1(loading, 0), OK);
    assert_eq!(next(loading).kind, CANCELLED);
    assert_eq!(ml2_close_v1(loading), OK);

    let h = open(&path);
    assert_eq!(next(h).kind, READY);
    assert_eq!(submit(h, 1, b"The sun", 64), OK);
    assert_eq!(next(h).kind, PIECE);
    assert_eq!(ml2_cancel_v1(h, 1), OK);
    assert_eq!(next(h).kind, CANCELLED);
    assert_eq!(submit(h, 2, b"The sun is bright", 511), OK);
    let error = next(h);
    assert_eq!((error.kind, error.request_id), (ERROR, 2));
    assert!(error.length > 0);
    assert_eq!(submit(h, 3, b"The sun", 1), OK);
    assert_eq!(next(h).kind, PIECE);
    assert_eq!(next(h).kind, FINISHED);
    assert_eq!(ml2_close_v1(h), OK);
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn cancel_prefill_trim_and_retry() {
    let h = open(&std::env::var("ML2_SMOL").unwrap());
    assert_eq!(submit(h, 1, b"a", 1), BUSY);
    assert_eq!(next(h).kind, READY);
    let prompt = " dog".repeat(300);
    assert_eq!(submit(h, 1, prompt.as_bytes(), 16), OK);
    assert_eq!(submit(h, 2, b"b", 1), BUSY);
    assert_eq!(ml2_cancel_v1(h, 2), INVALID);
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(ml2_cancel_v1(h, 1), OK);
    assert_eq!(ml2_trim_v1(h), OK);
    assert_eq!(next(h).kind, CANCELLED);
    assert_eq!(submit(h, 1, b"a", 1), INVALID);
    assert_eq!(submit(h, 2, b"The sun", 3), OK);
    loop {
        let event = next(h);
        assert_eq!(event.request_id, 2);
        if event.kind == PIECE {
            continue;
        }
        assert_eq!(event.kind, FINISHED);
        assert!(event.prompt_tokens > 0 && event.elapsed_us > 0);
        break;
    }
    assert_eq!(ml2_close_v1(h), OK);
}

fn condition(thermal_status: i32, power_saver: u32) -> Condition {
    Condition {
        size: size_of::<Condition>() as u32,
        version: 1,
        thermal_status,
        power_saver,
    }
}
fn calibrate(h: u64, id: u64, limit: u32) -> i32 {
    let request = Request {
        size: size_of::<Request>() as u32,
        version: 1,
        mode: 0,
        limit,
        request_id: id,
    };
    unsafe { ml2_calibrate_v1(h, &request, b"The sun".as_ptr(), 7) }
}

#[test]
fn condition_validation_and_refusal_at_open() {
    assert_eq!(size_of::<Condition>(), 16);
    let path = "missing-ml2-ffi-fixture.gguf";
    let mut h = 123;
    let mut start = |c: &Condition| unsafe {
        ml2_open_v2(&options(), c, path.as_ptr(), path.len() as u32, &mut h)
    };
    for bad in [condition(7, 0), condition(-2, 0), condition(0, 2)] {
        assert_eq!(start(&bad), INVALID);
    }
    assert_eq!(start(&condition(3, 0)), OK);
    let error = next(h);
    assert_eq!((error.kind, error.request_id), (ERROR, 0));
    assert!(error.bytes[..error.length as usize].starts_with(b"thermal status"));
    assert_eq!(unsafe { ml2_set_condition_v1(h, &condition(0, 0)) }, CLOSED);
    assert_eq!(ml2_close_v1(h), OK);
    assert_eq!(
        unsafe { ml2_set_condition_v1(h, std::ptr::null()) },
        INVALID
    );
    assert_eq!(calibrate(h, 1, 4), CLOSED);
}

#[test]
fn calibration_limits() {
    let h = open("missing-ml2-ffi-fixture.gguf");
    for limit in [0, 1, 33] {
        assert_eq!(calibrate(h, 1, limit), INVALID);
    }
    assert_eq!(next(h).kind, ERROR);
    assert_eq!(calibrate(h, 1, 2), CLOSED);
    assert_eq!(ml2_close_v1(h), OK);
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn calibrate_caches_and_respects_condition() {
    let h = open(&std::env::var("ML2_SMOL").unwrap());
    assert_eq!(next(h).kind, READY);
    assert_eq!(calibrate(h, 1, 4), OK);
    let first = next(h);
    assert_eq!((first.kind, first.length), (CALIBRATED, 2));
    assert!(first.generated > 0 && first.prompt_tokens > 0 && first.elapsed_us > 0);
    assert_eq!(calibrate(h, 2, 4), OK);
    let cached = next(h);
    assert_eq!(cached.kind, CALIBRATED);
    assert_eq!(cached.bytes[..2], first.bytes[..2]);
    assert_eq!(unsafe { ml2_set_condition_v1(h, &condition(0, 1)) }, OK);
    assert_eq!(calibrate(h, 3, 4), OK);
    assert_eq!(next(h).kind, ERROR);
    assert_eq!(unsafe { ml2_set_condition_v1(h, &condition(4, 0)) }, OK);
    assert_eq!(submit(h, 4, b"The sun", 1), OK);
    assert_eq!(next(h).kind, ERROR);
    assert_eq!(unsafe { ml2_set_condition_v1(h, &condition(0, 0)) }, OK);
    assert_eq!(submit(h, 5, b"The sun", 1), OK);
    assert_eq!(next(h).kind, PIECE);
    assert_eq!(next(h).kind, FINISHED);
    assert_eq!(ml2_close_v1(h), OK);
}

#[test]
fn prefix_reuse_validation() {
    let h = open("missing-ml2-ffi-fixture.gguf");
    for bad in [2, u32::MAX] {
        assert_eq!(ml2_set_prefix_reuse_v1(h, bad), INVALID);
    }
    assert_eq!(next(h).kind, ERROR);
    assert_eq!(ml2_set_prefix_reuse_v1(h, 1), CLOSED);
    assert_eq!(ml2_close_v1(h), OK);
    assert_eq!(ml2_set_prefix_reuse_v1(h, 0), CLOSED);
    assert_eq!(ml2_set_prefix_reuse_v1(h, 2), INVALID);
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn prefix_reuse_matches_cold_requests() {
    let h = open(&std::env::var("ML2_SMOL").unwrap());
    assert_eq!(next(h).kind, READY);
    // Several batches long, so a later request has a prefix to skip.
    let prompt = "The sun is bright and the sky is blue. ".repeat(8);
    let run = |id| {
        assert_eq!(submit(h, id, prompt.as_bytes(), 12), OK);
        let mut pieces = Vec::new();
        loop {
            let event = next(h);
            assert_eq!(event.request_id, id);
            if event.kind != PIECE {
                assert_eq!(event.kind, FINISHED);
                return (pieces, event.generated, event.prompt_tokens, event.ended);
            }
            pieces.push(event.bytes[..event.length as usize].to_vec());
        }
    };
    let cold = run(1);
    assert!(cold.2 > 32);
    assert_eq!(ml2_set_prefix_reuse_v1(h, 1), OK);
    // The first request with reuse on records the state, the second uses it.
    assert_eq!(run(2), cold);
    assert_eq!(run(3), cold);
    assert_eq!(ml2_trim_v1(h), OK);
    assert_eq!(run(4), cold);
    assert_eq!(ml2_set_prefix_reuse_v1(h, 0), OK);
    assert_eq!(run(5), cold);
    assert_eq!(ml2_close_v1(h), OK);
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn a_prepared_prefix_is_kept_across_sessions() {
    let text = "The sun is bright and the sky is blue. ".repeat(8);
    let path = std::env::temp_dir().join(format!("ml2-ffi-prefix-{}.bin", std::process::id()));
    let file = path.to_str().unwrap().as_bytes();
    let request = |id| Request {
        size: size_of::<Request>() as u32,
        version: 1,
        mode: 0,
        limit: 1,
        request_id: id,
    };
    let prepare = |h, id, file: &[u8]| unsafe {
        ml2_prepare_prefix_v1(
            h,
            &request(id),
            text.as_ptr(),
            text.len() as u32,
            file.as_ptr(),
            file.len() as u32,
        )
    };
    let mut ready = 0;
    for kept in [0, 1] {
        let h = open(&std::env::var("ML2_SMOL").unwrap());
        assert_eq!(next(h).kind, READY);
        assert_eq!(prepare(h, 1, b""), INVALID);
        assert_eq!(prepare(h, 1, b"a\0b"), INVALID);
        assert_eq!(prepare(h, 1, file), OK);
        let event = next(h);
        assert_eq!(
            (event.kind, event.ended, event.generated),
            (FINISHED, kept, 0)
        );
        assert!(event.prompt_tokens > 0);
        assert!(ready == 0 || ready == event.prompt_tokens);
        ready = event.prompt_tokens;
        assert_eq!(submit(h, 2, text.as_bytes(), 2), OK);
        while next(h).kind == PIECE {}
        assert_eq!(ml2_close_v1(h), OK);
    }
    std::fs::remove_file(&path).unwrap();
}
