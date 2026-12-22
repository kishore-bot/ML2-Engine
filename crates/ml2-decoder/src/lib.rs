//! Single-sequence CPU decoder for verified GGUF checkpoints.
#[cfg(feature = "adreno-smol")]
pub mod adreno;
mod profiles;
mod resources;
mod tokenizer;
pub use ml_tensor::{arm_isa, dispatch};
pub use profiles::{
    CoreSet, CpuSelection, CpuSettings, ExactPrefix, LoadProfile, MAX_BATCH, MathProfile, Model,
    PREFIX_PAGE, Phases, PrefixIdentity, RequestContext, RequestVocabulary, SavedPrefix,
    SessionLimits, StateMemory,
};
use tokenizer::Tokenizer;

mod ablation;
#[cfg(feature = "ablation")]
pub use ablation::selected as selected_ablation;
