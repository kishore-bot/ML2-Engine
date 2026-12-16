//! Single-sequence CPU decoder for verified GGUF checkpoints.
mod profiles;
mod resources;
mod tokenizer;
pub use ml_tensor::{arm_isa, dispatch};
pub use profiles::{
    CoreSet, CpuSelection, CpuSettings, ExactPrefix, LoadProfile, MAX_BATCH, MathProfile, Model,
    Phases, PrefixIdentity, Q5Backend, RequestContext, RequestVocabulary, SessionLimits,
    StateMemory,
};
use tokenizer::Tokenizer;

mod ablation;
#[cfg(feature = "ablation")]
pub use ablation::selected as selected_ablation;
