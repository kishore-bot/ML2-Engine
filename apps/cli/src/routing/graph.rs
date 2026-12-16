//! The prompt and token graphs must be bound to the same verified GGUF.
use super::parse_ids;
use ml2_runtime::Session;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::File,
    io::{Read, Write},
    path::PathBuf,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const REJECTED: &str = "dca0aac1bc787b86041fecff3410ef037db5e42aae35dcd438307621575ca264";
const SMOL: &str = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d";
struct Context {
    path: PathBuf,
    graph: String,
}
pub(super) struct Graph {
    runner: PathBuf,
    decode: Context,
    prefill: Option<Context>,
}
fn var(name: &str) -> Result<String, String> {
    env::var(name).map_err(|_| format!("missing {name}"))
}
impl Context {
    fn load(prefix: &str, auto: bool, room: Option<u64>) -> Result<Self, String> {
        let path = PathBuf::from(var(&format!("{prefix}_CONTEXT"))?);
        let graph = var(&format!("{prefix}_GRAPH"))?;
        let expected = var(&format!("{prefix}_CONTEXT_SHA256"))?;
        if auto && expected.eq_ignore_ascii_case(REJECTED) {
            return Err("unqualified W8A16 graph".into());
        }
        if !path.is_absolute() || !path.is_file() || graph.trim().is_empty() {
            return Err("HTP needs an absolute file path and graph name".into());
        }
        let mut f = File::open(&path).map_err(|e| e.to_string())?;
        let bytes = f.metadata().map_err(|e| e.to_string())?.len();
        if bytes == 0 || room.is_some_and(|n| bytes > n) {
            return Err("empty HTP context or insufficient available memory".into());
        }
        let mut sha = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            sha.update(&buf[..n]);
        }
        let actual = sha
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        if actual != expected {
            return Err("HTP context digest mismatch".into());
        }
        Ok(Self { path, graph })
    }
}
impl Graph {
    pub(super) fn load(
        s: &Session,
        prompt_len: usize,
        auto: bool,
        room: Option<u64>,
    ) -> Result<Self, String> {
        let runner = PathBuf::from(var("ML2_HTP_RUNNER")?);
        if !runner.is_absolute() || !runner.is_file() {
            return Err("HTP requires an absolute runner path".into());
        }
        if s.model_hash() != SMOL || s.model_hash() != var("ML2_HTP_GGUF_SHA256")? {
            return Err("HTP tokenizer/model mismatch".into());
        }
        let decode = Context::load("ML2_HTP", auto, room)?;
        let requested = [
            "ML2_HTP_AR128_CONTEXT",
            "ML2_HTP_AR128_GRAPH",
            "ML2_HTP_AR128_CONTEXT_SHA256",
        ]
        .iter()
        .any(|name| env::var_os(name).is_some());
        let prefill = if prompt_len >= 128 && requested {
            Some(Context::load("ML2_HTP_AR128", auto, room)?)
        } else {
            None
        };
        Ok(Self {
            runner,
            decode,
            prefill,
        })
    }
    fn command(&self, prompt_len: usize, limit: usize, stop_ids: &[usize]) -> Command {
        let mut cmd = Command::new(&self.runner);
        let chunk = self.prefill.as_ref().filter(|_| prompt_len >= 128);
        cmd.arg(if chunk.is_some() {
            "decode128"
        } else {
            "decode"
        })
        .arg(&self.decode.path)
        .arg(&self.decode.graph);
        if let Some(c) = chunk {
            cmd.arg(&c.path).arg(&c.graph);
        }
        cmd.arg("-")
            .arg(limit.to_string())
            .args(stop_ids.iter().map(usize::to_string));
        cmd
    }
    pub(super) fn run(
        &self,
        s: &mut Session,
        prompt: &[i32],
        limit: usize,
    ) -> Result<Vec<usize>, String> {
        s.check_native_budget().map_err(|e| e.to_string())?;
        let mut child = self
            .command(prompt.len(), limit, &s.stop_ids())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let bytes: Vec<_> = prompt.iter().flat_map(|id| id.to_le_bytes()).collect();
        let writer = thread::spawn(move || stdin.write_all(&bytes));
        let reader = thread::spawn(move || {
            let mut result = Vec::new();
            stdout
                .take((limit * 12 + 2) as u64)
                .read_to_end(&mut result)?;
            Ok::<_, std::io::Error>(result)
        });
        let start = Instant::now();
        let status = (|| loop {
            if let Some(exit) = child.try_wait().map_err(|e| e.to_string())? {
                break Ok::<_, String>(exit);
            }
            if start.elapsed() > Duration::from_secs(1800) {
                break Err("HTP timed out".into());
            }
            s.check_native_budget().map_err(|e| e.to_string())?;
            thread::sleep(Duration::from_millis(10));
        })();
        if status.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let write = writer.join();
        let read = reader.join();
        if !status?.success() {
            return Err("HTP process failed".into());
        }
        write
            .map_err(|_| "HTP writer stopped")?
            .map_err(|e| e.to_string())?;
        let ids = parse_ids(
            &read
                .map_err(|_| "HTP reader stopped")?
                .map_err(|e| e.to_string())?,
            limit,
        )?;
        if ids.iter().any(|&id| s.visible_token(id).is_none()) {
            return Err("HTP emitted invalid ID".into());
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dispatch_only_complete_chunks() {
        let ctx = |name: &str| Context {
            path: PathBuf::from(format!("/{name}")),
            graph: name.to_string(),
        };
        let g = Graph {
            runner: "/runner".into(),
            decode: ctx("ar1"),
            prefill: Some(ctx("ar128")),
        };
        let args = |n| {
            g.command(n, 9, &[4, 0])
                .get_args()
                .map(|x| x.to_str().unwrap().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(args(127), ["decode", "/ar1", "ar1", "-", "9", "4", "0"]);
        assert_eq!(
            args(128),
            [
                "decode128",
                "/ar1",
                "ar1",
                "/ar128",
                "ar128",
                "-",
                "9",
                "4",
                "0"
            ]
        );
        assert_eq!(args(257), args(128));
        let g = Graph { prefill: None, ..g };
        assert_eq!(g.command(512, 9, &[]).get_args().next().unwrap(), "decode");
    }
}
