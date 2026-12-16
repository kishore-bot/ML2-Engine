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
