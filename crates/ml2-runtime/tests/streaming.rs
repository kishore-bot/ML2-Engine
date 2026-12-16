#![cfg(feature = "async-stream")]
use ml2_runtime::{
    Config, Input, Kernels,
    streaming::{Engine, Event},
};

#[tokio::test]
#[ignore = "requires ML2_SMOL"]
async fn cancel_then_reuse_for_byte_exact_completion() {
    let engine = Engine::open(
        std::env::var_os("ML2_SMOL").unwrap(),
        Config {
            threads: 2,
            context: 256,
            ..Config::default()
        },
        Kernels {
            split_decode: true,
            multi_token: true,
            ..Kernels::default()
        },
    )
    .await
    .unwrap();
    let ask = |n| {
        engine
            .submit(Input::Completion("The board voted to"), n)
            .unwrap()
    };
    let mut cancelled = ask(64);
    assert!(matches!(cancelled.recv().await, Some(Ok(Event::Piece(_)))));
    drop(cancelled);
    let mut response = ask(8);
    drop(engine);
    let mut bytes = Vec::new();
    loop {
        match response.recv().await.unwrap().unwrap() {
            Event::Piece(b) => bytes.extend(b),
            Event::Finished(m) => {
                assert_eq!(m.generated, 8);
                break;
            }
        }
    }
    assert!(response.recv().await.is_none());
    assert_eq!(bytes, b" approve the new policy, which includes a");
}
