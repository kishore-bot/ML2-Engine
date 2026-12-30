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

fn request_v2(id: u64, limit: u32) -> RequestV2 {
    RequestV2 {
        size: size_of::<RequestV2>() as u32,
        version: VERSION,
        mode: 0,
        limit,
        request_id: id,
        prefix_slot: 0,
        flags: 0,
        stops: std::ptr::null(),
        stop_count: 0,
        reserved: 0,
        grammar: std::ptr::null(),
        grammar_length: 0,
        reserved2: 0,
        sampling: std::ptr::null(),
    }
}

fn sampling(temperature: f32) -> Sampling {
    Sampling {
        size: size_of::<Sampling>() as u32,
        version: VERSION,
        temperature,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        top_k: 0,
        repeat_last_n: 64,
        seed: 0,
    }
}

#[test]
fn v2_layout_and_validation() {
    use std::mem::offset_of;
    assert_eq!(size_of::<StopString>(), 16);
    assert_eq!(offset_of!(StopString, length), 8);
    assert_eq!(offset_of!(StopString, reserved), 12);
    assert_eq!(size_of::<Sampling>(), 40);
    assert_eq!(offset_of!(Sampling, temperature), 8);
    assert_eq!(offset_of!(Sampling, top_p), 12);
    assert_eq!(offset_of!(Sampling, min_p), 16);
    assert_eq!(offset_of!(Sampling, repeat_penalty), 20);
    assert_eq!(offset_of!(Sampling, top_k), 24);
    assert_eq!(offset_of!(Sampling, repeat_last_n), 28);
    assert_eq!(offset_of!(Sampling, seed), 32);
    assert_eq!(size_of::<RequestV2>(), 72);
    assert_eq!(offset_of!(RequestV2, request_id), 16);
    assert_eq!(offset_of!(RequestV2, prefix_slot), 24);
    assert_eq!(offset_of!(RequestV2, flags), 28);
    assert_eq!(offset_of!(RequestV2, stops), 32);
    assert_eq!(offset_of!(RequestV2, stop_count), 40);
    assert_eq!(offset_of!(RequestV2, reserved), 44);
    assert_eq!(offset_of!(RequestV2, grammar), 48);
    assert_eq!(offset_of!(RequestV2, grammar_length), 56);
    assert_eq!(offset_of!(RequestV2, reserved2), 60);
    assert_eq!(offset_of!(RequestV2, sampling), 64);
    assert_eq!(size_of::<EventV2>(), 4160);
    assert_eq!(offset_of!(EventV2, request_id), 8);
    assert_eq!(offset_of!(EventV2, kind), 16);
    assert_eq!(offset_of!(EventV2, length), 20);
    assert_eq!(offset_of!(EventV2, generated), 24);
    assert_eq!(offset_of!(EventV2, prompt_tokens), 28);
    assert_eq!(offset_of!(EventV2, ended), 32);
    assert_eq!(offset_of!(EventV2, token_id), 36);
    assert_eq!(offset_of!(EventV2, logprob), 40);
    assert_eq!(offset_of!(EventV2, has_logprob), 44);
    assert_eq!(offset_of!(EventV2, elapsed_us), 48);
    assert_eq!(offset_of!(EventV2, first_token_us), 56);
    assert_eq!(offset_of!(EventV2, bytes), 64);

    let h = open("missing-ml2-ffi-fixture.gguf");
    let mut ev2 = EventV2::new(0, 0, &[]);

    // Slot validation
    assert_eq!(ml2_set_prefix_slot_v1(h, 4), INVALID);
    assert_eq!(ml2_set_prefix_slot_v1(h, u32::MAX), INVALID);
    assert_eq!(ml2_clear_prefix_slot_v1(h, 4), INVALID);
    assert_eq!(ml2_clear_prefix_slot_v1(h, u32::MAX), INVALID);

    // Header / request validation
    assert_eq!(
        unsafe { ml2_submit_v2(h, std::ptr::null(), b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.size -= 1;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.version = 2;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.prefix_slot = 4;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.flags = 1 << 31;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.reserved = 1;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.reserved2 = 1;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );

    // Bad stop string (empty, null ptr, nonzero reserved)
    let empty_stop = StopString {
        bytes: b"".as_ptr(),
        length: 0,
        reserved: 0,
    };
    let mut bad = request_v2(1, 8);
    bad.stops = &empty_stop;
    bad.stop_count = 1;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad = request_v2(1, 8);
    bad.stops = std::ptr::null();
    bad.stop_count = 1;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let res_stop = StopString {
        bytes: b"x".as_ptr(),
        length: 1,
        reserved: 1,
    };
    let mut bad = request_v2(1, 8);
    bad.stops = &res_stop;
    bad.stop_count = 1;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );

    // Bad grammar
    let bad_grammar = b"not a valid grammar";
    let mut bad = request_v2(1, 8);
    bad.grammar = bad_grammar.as_ptr();
    bad.grammar_length = bad_grammar.len() as u32;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );

    // Bad sampling
    let bad_samp = sampling(-1.0);
    let mut bad = request_v2(1, 8);
    bad.sampling = &bad_samp;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad_hdr = sampling(0.0);
    bad_hdr.size -= 1;
    let mut bad = request_v2(1, 8);
    bad.sampling = &bad_hdr;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );
    let mut bad_top_p = sampling(0.5);
    bad_top_p.top_p = 1.5;
    let mut bad = request_v2(1, 8);
    bad.sampling = &bad_top_p;
    assert_eq!(
        unsafe { ml2_submit_v2(h, &bad, b"hi".as_ptr(), 2) },
        INVALID
    );

    // Token submission validation
    let ids = [1_i32, 2, 3];
    let req = request_v2(1, 8);
    assert_eq!(
        unsafe { ml2_submit_tokens_v1(h, &req, std::ptr::null(), 3) },
        INVALID
    );
    assert_eq!(
        unsafe { ml2_submit_tokens_v1(h, &req, ids.as_ptr(), 0) },
        INVALID
    );
    assert_eq!(
        unsafe { ml2_submit_tokens_v1(h, &req, ids.as_ptr(), 505) },
        INVALID
    );

    // prepare_prefix_v2 validation
    let preq = Request {
        size: size_of::<Request>() as u32,
        version: VERSION,
        mode: 0,
        limit: 1,
        request_id: 1,
    };
    assert_eq!(
        unsafe { ml2_prepare_prefix_v2(h, &preq, 4, b"hi".as_ptr(), 2, b"/tmp/p".as_ptr(), 6) },
        INVALID
    );
    assert_eq!(
        unsafe { ml2_prepare_prefix_v2(h, &preq, 0, b"hi".as_ptr(), 2, b"".as_ptr(), 0) },
        INVALID
    );
    assert_eq!(
        unsafe { ml2_prepare_prefix_v2(h, &preq, 0, b"hi".as_ptr(), 2, b"a\0b".as_ptr(), 3) },
        INVALID
    );

    // poll_v2 / wait_event_v2 validation
    assert_eq!(unsafe { ml2_poll_v2(h, std::ptr::null_mut()) }, INVALID);
    assert_eq!(
        unsafe { ml2_wait_event_v2(h, 0, std::ptr::null_mut()) },
        INVALID
    );
    let mut bad_ev = EventV2::new(0, 0, &[]);
    bad_ev.size -= 1;
    assert_eq!(unsafe { ml2_poll_v2(h, &mut bad_ev) }, INVALID);
    assert_eq!(unsafe { ml2_wait_event_v2(h, 0, &mut bad_ev) }, INVALID);
    let mut bad_ev = EventV2::new(0, 0, &[]);
    bad_ev.version = 2;
    assert_eq!(unsafe { ml2_poll_v2(h, &mut bad_ev) }, INVALID);
    assert_eq!(unsafe { ml2_wait_event_v2(h, 0, &mut bad_ev) }, INVALID);

    // Consume queued ERROR via wait_event_v2
    assert_eq!(unsafe { ml2_wait_event_v2(h, 60_000, &mut ev2) }, OK);
    assert_eq!((ev2.kind, ev2.request_id, ev2.has_logprob), (ERROR, 0, 0));
    assert!(ev2.length > 0);

    // Failed / stale handle checks
    assert_eq!(ml2_set_prefix_slot_v1(h, 0), CLOSED);
    assert_eq!(ml2_clear_prefix_slot_v1(h, 0), CLOSED);
    assert_eq!(ml2_trim_light_v1(h), CLOSED);
    assert_eq!(unsafe { ml2_submit_v2(h, &req, b"hi".as_ptr(), 2) }, CLOSED);
    assert_eq!(
        unsafe { ml2_submit_tokens_v1(h, &req, ids.as_ptr(), 3) },
        CLOSED
    );
    assert_eq!(
        unsafe { ml2_prepare_prefix_v2(h, &preq, 0, b"hi".as_ptr(), 2, b"/tmp/p".as_ptr(), 6) },
        CLOSED
    );
    assert_eq!(unsafe { ml2_poll_v2(h, &mut ev2) }, CLOSED);
    assert_eq!(unsafe { ml2_wait_event_v2(h, 0, &mut ev2) }, CLOSED);

    assert_eq!(ml2_close_v1(h), OK);
    assert_eq!(ml2_set_prefix_slot_v1(h, 0), CLOSED);
    assert_eq!(ml2_clear_prefix_slot_v1(h, 0), CLOSED);
    assert_eq!(ml2_trim_light_v1(h), CLOSED);
}

#[test]
fn emit_v2_attaches_logprob_to_first_chunk_and_handles_oversized_piece() {
    let shared = worker::Shared::new(512);
    let big = vec![b'a'; BYTES + 10];
    let ev = ml2_runtime::TokenEvent {
        id: 42,
        piece: &big,
        logprob: Some(-0.25),
    };
    assert!(shared.emit_v2(7, ev));
    let first = shared.poll().unwrap();
    let second = shared.poll().unwrap();
    assert_eq!(
        (first.kind, first.token_id, first.has_logprob),
        (PIECE, 42, 1)
    );
    assert_eq!(first.logprob, -0.25);
    assert_eq!(first.length as usize, BYTES);
    assert_eq!(
        (second.kind, second.token_id, second.has_logprob),
        (PIECE, u32::MAX, 0)
    );
    assert_eq!(second.length as usize, 10);

    // Empty piece with logprob still emits one event carrying token_id/logprob.
    let empty_ev = ml2_runtime::TokenEvent {
        id: 99,
        piece: &[],
        logprob: Some(-1.5),
    };
    assert!(shared.emit_v2(7, empty_ev));
    let e = shared.poll().unwrap();
    assert_eq!(
        (e.kind, e.token_id, e.has_logprob, e.length),
        (PIECE, 99, 1, 0)
    );
    assert_eq!(e.logprob, -1.5);
}
