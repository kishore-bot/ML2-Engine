//! Multi-turn chat. Each turn must match a fresh evaluation of the whole
//! transcript, whatever the thread count and guess-ahead setting.
//! The model tests need real checkpoints: set ML2_SMOL, ML2_LFM, ML2_QWEN25
//! and/or ML2_LLAMA32, and run them with --test-threads 1.
use ml2_runtime::{Config, Error, Metrics, Session};
use std::sync::atomic::AtomicBool;

const USERS: [&str; 3] = [
    "What is the capital of France?",
    "And what language do the people there speak?",
    "Name one famous landmark in that city.",
];

fn config(threads: usize, context: usize) -> Config {
    Config {
        threads,
        context,
        batch: 8,
        ..Config::default()
    }
}

/// Send one turn and collect its reply bytes.
fn turn(session: &mut Session, user: &str, limit: usize) -> Result<(Vec<u8>, Metrics), Error> {
    let mut reply = Vec::new();
    let metrics = session.chat_turn(user, limit, &AtomicBool::new(false), |piece| {
        reply.extend_from_slice(piece);
        true
    })?;
    Ok((reply, metrics))
}

/// Full conversation with memory. Returns each reply and the tokens the
/// session reused on that turn. Each turn is also checked against a cold
/// evaluation of the same transcript IDs on `fresh`.
fn conversation(session: &mut Session, fresh: &mut Session, limit: usize) -> Vec<(Vec<u8>, usize)> {
    session.begin_conversation();
    let mut out = Vec::new();
    for user in USERS {
        let ids = session.conversation_prompt(user).unwrap();
        let (reply, _) = turn(session, user, limit).unwrap();
        let mut cold = Vec::new();
        fresh
            .generate_tokens(&ids, limit, &AtomicBool::new(false), |piece| {
                cold.extend_from_slice(piece);
                true
            })
            .unwrap();
        assert_eq!(
            reply,
            cold,
            "turn {} differs from a fresh transcript",
            out.len() + 1
        );
        out.push((reply, session.reused_tokens()));
    }
    // A turn taken back leaves no trace, and works once.
    let (ids, turns) = (session.conversation_prompt("x").unwrap(), USERS.len());
    let (first, _) = turn(session, USERS[0], limit).unwrap();
    session.undo_turn();
    session.undo_turn();
    assert_eq!(session.conversation_turns(), turns);
    assert_eq!(session.conversation_prompt("x").unwrap(), ids);
    let (again, _) = turn(session, USERS[0], limit).unwrap();
    assert_eq!(first, again);
    session.end_conversation();
    out
}

#[test]
#[ignore = "needs ML2_SMOL and ML2_LFM, real checkpoints"]
fn conversation_turns_match_fresh_transcripts() {
    for name in ["ML2_SMOL", "ML2_LFM"] {
        check_checkpoint(name);
    }
}

#[test]
#[ignore = "needs ML2_QWEN25 and ML2_LLAMA32, real checkpoints"]
fn new_family_conversation_turns_match_fresh_transcripts() {
    for name in ["ML2_QWEN25", "ML2_LLAMA32"] {
        check_checkpoint(name);
    }
}

/// Checks one checkpoint named by an environment variable. Unset means skipped.
fn check_checkpoint(name: &str) {
    let Some(path) = std::env::var_os(name) else {
        return;
    };
    // Baseline: two threads, guess-ahead off.
    // SAFETY: the model tests are ignored and run with --test-threads 1,
    // so no other test reads the variable at the same time.
    unsafe { std::env::set_var("ML2_SPEC_NGRAM", "0") };
    let mut session = Session::open(&path, config(2, 512)).unwrap();
    let mut fresh = Session::open(&path, config(2, 512)).unwrap();
    let base = conversation(&mut session, &mut fresh, 24);
    assert!(base.iter().all(|(reply, _)| !reply.is_empty()), "{name}");
    // Later turns resume from earlier prompt batches.
    assert!(base[1].1 > 0 && base[2].1 > 0, "{name} reused nothing");

    // Same replies with one thread, and with guess-ahead on.
    let mut single = Session::open(&path, config(1, 512)).unwrap();
    let mut single_fresh = Session::open(&path, config(1, 512)).unwrap();
    let one = conversation(&mut single, &mut single_fresh, 24);
    let replies = |v: &[(Vec<u8>, usize)]| v.iter().map(|(r, _)| r.clone()).collect::<Vec<_>>();
    assert_eq!(replies(&one), replies(&base), "{name} threads");
    // SAFETY: as above, nothing else reads the variable in this binary.
    unsafe { std::env::set_var("ML2_SPEC_NGRAM", "4") };
    let mut spec = Session::open(&path, config(2, 512)).unwrap();
    let mut spec_fresh = Session::open(&path, config(2, 512)).unwrap();
    let guessed = conversation(&mut spec, &mut spec_fresh, 24);
    unsafe { std::env::remove_var("ML2_SPEC_NGRAM") };
    assert_eq!(replies(&guessed), replies(&base), "{name} guess-ahead");
}

#[test]
#[ignore = "needs ML2_SMOL or ML2_LFM, real checkpoints"]
fn cancelled_and_full_turns_leave_the_transcript_unchanged() {
    let path = std::env::var_os("ML2_LFM")
        .or_else(|| std::env::var_os("ML2_SMOL"))
        .expect("set ML2_LFM or ML2_SMOL");
    let mut session = Session::open(&path, config(2, 128)).unwrap();
    let mut fresh = Session::open(&path, config(2, 128)).unwrap();
    session.begin_conversation();
    let (first, _) = turn(&mut session, USERS[0], 8).unwrap();
    let tokens = session.conversation_tokens();

    // Cancelled by the consumer after one piece: nothing is committed.
    let cancel = AtomicBool::new(false);
    let result = session.chat_turn(USERS[1], 8, &cancel, |_| false);
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(session.conversation_turns(), 1);
    assert_eq!(session.conversation_tokens(), tokens);

    // The same message afterwards gives the reply of a fresh transcript.
    let ids = session.conversation_prompt(USERS[1]).unwrap();
    let (again, _) = turn(&mut session, USERS[1], 8).unwrap();
    let mut cold = Vec::new();
    fresh
        .generate_tokens(&ids, 8, &AtomicBool::new(false), |p| {
            cold.extend_from_slice(p);
            true
        })
        .unwrap();
    assert_eq!(again, cold);
    assert_eq!(session.conversation_turns(), 2);
    assert!(!first.is_empty());

    // Fill the context. A turn that does not fit fails and changes nothing.
    let mut filler = "A long message about the same subject. ".repeat(4);
    let before = session.conversation_tokens();
    let turns = session.conversation_turns();
    let mut sent = 0;
    loop {
        let grown = session.conversation_tokens();
        match turn(&mut session, &filler, 8) {
            Ok(_) => {
                assert!(session.conversation_tokens() > grown);
                sent += 1;
            }
            Err(e) => {
                assert_eq!(e.to_string(), "conversation is full; start a new one");
                // The failed turn changed nothing.
                assert_eq!(session.conversation_tokens(), grown);
                assert_eq!(session.conversation_turns(), turns + sent);
                break;
            }
        }
        filler.push_str(" More words follow here.");
    }
    assert!(session.conversation_tokens() > before);
    session.end_conversation();
    assert!(session.conversation_prompt(USERS[2]).is_err());
}

#[test]
#[ignore = "needs ML2_LFM, real checkpoint; prints timings"]
fn second_turn_first_token_with_and_without_memory() {
    let path = std::env::var_os("ML2_LFM").expect("set ML2_LFM");
    let mut session = Session::open(&path, config(2, 512)).unwrap();
    let mut fresh = Session::open(&path, config(2, 512)).unwrap();
    session.begin_conversation();
    let (_, first) = turn(&mut session, USERS[0], 24).unwrap();
    // Each later turn: the same prompt evaluated cold on `fresh`, and with memory.
    let mut report = format!(
        "turn1 prompt={} first={:?}",
        first.prompt_tokens, first.first_token
    );
    for user in &USERS[1..] {
        let ids = session.conversation_prompt(user).unwrap();
        let cold = fresh
            .generate_tokens(&ids, 24, &AtomicBool::new(false), |_| true)
            .unwrap();
        let (_, warm) = turn(&mut session, user, 24).unwrap();
        report.push_str(&format!(
            " | prompt={} reused={} memory_first={:?} cold_first={:?}",
            warm.prompt_tokens,
            session.reused_tokens(),
            warm.first_token,
            cold.first_token
        ));
    }
    eprintln!("{report}");
    session.end_conversation();
}
