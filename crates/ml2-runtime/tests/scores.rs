//! Compare the scores of two kernel settings on the same forced tokens.
//!
//! The switches are read once per process, so this runs twice. The first run
//! has no file at ML2_SCORES and writes its greedy tokens and scores there.
//! The second run replays those tokens and prints the differences.
use ml2_runtime::{Config, Input, Session};
use std::sync::atomic::AtomicBool;

const STEPS: usize = 48;
const PROMPTS: [&str; 6] = [
    "Explain how a bicycle stays upright, and describe one experiment that tests the idea.",
    "Write a Python function that merges two sorted lists, then explain its running time.",
    "The committee met on 4 March to review the budget. Travel costs had risen by 12 percent, \
     while printing costs had fallen. The members agreed to move the summer event to June. \
     Summarise the meeting in one sentence.",
    "Une phrase en français, puis sa traduction en anglais :",
    "Q: A train leaves at 9:40 and arrives at 13:05. How long is the journey?\nA:",
    "In 1969, the first people to walk on the Moon were",
];

#[test]
#[ignore = "requires ML2_QWEN and ML2_SCORES"]
fn compare_scores_on_forced_tokens() {
    let path = std::path::PathBuf::from(std::env::var_os("ML2_SCORES").unwrap());
    let config = Config {
        threads: 4,
        context: 2048,
        ..Config::default()
    };
    let mut session = Session::open(std::env::var_os("ML2_QWEN").unwrap(), config).unwrap();
    // A long prompt shows errors that grow with the attended history.
    let long = format!("{}{}", PROMPTS[2].repeat(14), PROMPTS[0]);
    let prompts: Vec<&str> = PROMPTS.into_iter().chain([long.as_str()]).collect();
    let saved = std::fs::read(&path).ok();
    let mut words = saved.as_deref().unwrap_or(&[]).as_chunks::<4>().0.iter();
    let mut next = || u32::from_le_bytes(*words.next().unwrap());
    let mut out = Vec::new();
    let (mut total, mut flips) = (0, 0);
    for (index, prompt) in prompts.into_iter().enumerate() {
        let mut base: Vec<(usize, Vec<f32>)> = Vec::new();
        if saved.is_some() {
            for _ in 0..next() {
                let token = next() as usize;
                let scores = (0..next()).map(|_| f32::from_bits(next())).collect();
                base.push((token, scores));
            }
        }
        let targets: Vec<usize> = base.iter().map(|b| b.0).collect();
        let limit = if saved.is_some() { base.len() } else { STEPS };
        let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
        let (mut worst, mut kl_sum, mut prompt_flips) = (0f32, 0f64, Vec::new());
        session
            .replay(
                Input::Completion(prompt),
                limit,
                &targets,
                &AtomicBool::new(false),
                |p, scores| {
                    if let Some((token, old)) = base.get(p.index) {
                        // Scores are only defined up to a shared offset.
                        let shift = scores[*token] - old[*token];
                        for (a, b) in scores.iter().zip(old) {
                            // Far below the top a difference has no effect.
                            if *b > old[*token] - 15. {
                                worst = worst.max((a - b - shift).abs());
                            }
                        }
                        kl_sum += divergence(old, scores);
                        if p.best != *token {
                            let margin = old[*token] - old[p.best];
                            prompt_flips.push((p.index, margin));
                        }
                    } else {
                        rows.push((p.best, scores.to_vec()));
                    }
                    true
                },
            )
            .unwrap_or_else(|e| assert!(saved.is_none() && !rows.is_empty(), "{e:?}"));
        if saved.is_some() {
            println!(
                "scores prompt={index} steps={limit} max_diff={worst:.4} mean_kl={:.2e} \
                 top_changed={prompt_flips:?}",
                kl_sum / limit as f64
            );
            total += limit;
            flips += prompt_flips.len();
        } else {
            out.extend((rows.len() as u32).to_le_bytes());
            for (token, scores) in &rows {
                out.extend((*token as u32).to_le_bytes());
                out.extend((scores.len() as u32).to_le_bytes());
                out.extend(scores.iter().flat_map(|s| s.to_bits().to_le_bytes()));
            }
        }
    }
    if saved.is_none() {
        std::fs::write(&path, out).unwrap();
    } else {
        println!("scores total_steps={total} top_changed={flips}");
    }
}

/// KL(old || new) over the whole vocabulary.
fn divergence(old: &[f32], new: &[f32]) -> f64 {
    let log_total = |x: &[f32]| {
        let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        peak + x
            .iter()
            .map(|&v| (f64::from(v) - peak).exp())
            .sum::<f64>()
            .ln()
    };
    let (a, b) = (log_total(old), log_total(new));
    old.iter()
        .zip(new)
        .map(|(&p, &q)| {
            let (p, q) = (f64::from(p) - a, f64::from(q) - b);
            p.exp() * (p - q)
        })
        .sum()
}
