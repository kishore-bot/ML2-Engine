//! Single-variable comparisons for the benchmark binary. A normal release
//! compiles out all controls and has no environment lookups in these paths.
#[cfg(feature = "ablation")]
pub fn selected() -> Result<&'static str, &'static str> {
    use std::sync::OnceLock;
    static CASE: OnceLock<Result<String, &'static str>> = OnceLock::new();
    CASE.get_or_init(|| {
        let case = match std::env::var("ML2_DISABLE") {
            Err(std::env::VarError::NotPresent) => "none".to_string(),
            Err(_) => return Err("invalid ML2_DISABLE encoding"),
            Ok(case) => case,
        };
        match case.as_str() {
            "none" | "resident" | "tokenizer" | "attention" | "memory" | "scratch" | "qkv"
            | "rope" => Ok(case),
            _ => Err("unknown ML2_DISABLE case"),
        }
    })
    .as_deref()
    .map_err(|e| *e)
}

#[inline(always)]
pub(crate) fn disabled(_name: &'static str) -> bool {
    #[cfg(feature = "ablation")]
    {
        selected() == Ok(_name)
    }
    #[cfg(not(feature = "ablation"))]
    {
        false
    }
}
