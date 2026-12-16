use ml2_decoder::{Model, PrefixIdentity};
use std::path::Path;

#[test]
#[ignore = "needs ML2_SMOL and ML2_LFM, default FP16 KV"]
fn replay_is_exact_and_invalidates_on_scope_or_token_change() {
    let key = PrefixIdentity {
        owner: 1,
        template: 1,
    };
    for name in ["ML2_SMOL", "ML2_LFM"] {
        let path = std::env::var_os(name).unwrap();
        let mut model = Model::open_with_weight_budget(Path::new(&path), 1 << 20, 1 << 30).unwrap();
        let input: Vec<_> = (32..70).collect();
        let expected = {
            let mut ctx = model.open_request(40, 17, 4, 512 << 20).unwrap();
            ctx.append_prefix(&input[..17]).unwrap();
            ctx.append_prefix(&input[17..34]).unwrap();
            ctx.evaluate(&input[34..]).unwrap();
            ctx.logits().unwrap().to_vec()
        };
        let ctx = model.open_request(40, 17, 4, 512 << 20).unwrap();
        assert!(ctx.prepare_prefix(key, &input[..17], 0).is_err());
        for change in 0..4 {
            let ctx = model.open_request(40, 17, 4, 512 << 20).unwrap();
            let mut prefix = ctx.prepare_prefix(key, &input[..17], 1 << 20).unwrap();
            if change == 0 {
                let mut other = input.clone();
                other[17] += 1;
                prefix.score(key, &other).unwrap();
                let got = prefix.score(key, &input).unwrap();
                assert!(
                    got.iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(
                    prefix.state_memory().convolution_bytes > 0,
                    name == "ML2_LFM"
                );
                prefix.trim();
            } else {
                let mut changed = input.clone();
                let mut identity = key;
                match change {
                    1 => identity.owner += 1,
                    2 => identity.template += 1,
                    _ => changed[0] += 1,
                }
                assert!(prefix.score(identity, &changed).is_err());
            }
            assert_eq!(prefix.state_memory().kv_bytes, 0);
            assert!(prefix.score(key, &input).is_err());
        }
    }
}
