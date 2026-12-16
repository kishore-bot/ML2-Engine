//! Single-sequence CPU decoder for verified GGUF checkpoints.
mod profiles;
mod resources;
mod tokenizer;
pub use profiles::{
    CoreSet, CpuSelection, CpuSettings, MAX_BATCH, MathProfile, Model, Phases, Q5Backend,
    RequestContext, RequestVocabulary,
};
use tokenizer::Tokenizer;

mod ablation;
#[cfg(feature = "ablation")]
pub use ablation::selected as selected_ablation;
