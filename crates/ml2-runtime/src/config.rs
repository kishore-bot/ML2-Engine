use crate::Error;
use ml2_policy::Budget;

/// Prompt tokens per batch. Cancellation waits for the current batch.
pub(crate) const BATCH: usize = 48;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub context: usize,
    pub batch: usize,
    pub threads: usize,
    pub reserve_bytes: u64,
    pub tile_bytes: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            context: 2048,
            batch: BATCH,
            threads: ml2_hardware::recommend_threads(),
            reserve_bytes: 512 << 20,
            tile_bytes: 1 << 20,
        }
    }
}

impl Config {
    pub(crate) fn session_limits(self) -> ml2_decoder::SessionLimits {
        ml2_decoder::SessionLimits {
            context: self.context,
            batch: self.batch,
            reserve: self.reserve_bytes,
        }
    }
    pub(crate) fn validate(self) -> Result<Budget, Error> {
        if !(2..=8192).contains(&self.context)
            || !(1..=self.context.min(ml2_decoder::MAX_BATCH)).contains(&self.batch)
            || !(1..=64).contains(&self.threads)
            || !((64 << 10)..=(8 << 20)).contains(&self.tile_bytes)
        {
            return Err(Error::Invalid(
                "expected context 2..8192, batch 1..min(context,128), threads 1..64 and tile 64 KiB..8 MiB",
            ));
        }
        Ok(Budget {
            threads: self.threads,
            batch: self.batch,
        })
    }
}
