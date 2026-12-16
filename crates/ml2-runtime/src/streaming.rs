//! Optional Tokio bridge. One OS thread owns a reusable Session and its CPU
//! pool. A slow client bounds generation by filling the token channel.
use super::{Config, Error, Input, Kernels, Metrics, Session};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::{mpsc, oneshot};

struct CancelOpen(Arc<AtomicBool>);
impl Drop for CancelOpen {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

const PIECES: usize = 8;
const PENDING: usize = 2;

#[derive(Clone)]
pub struct Engine {
    jobs: mpsc::Sender<Job>,
}

struct Job {
    text: String,
    chat: bool,
    limit: usize,
    cancel: Arc<AtomicBool>,
    output: mpsc::Sender<Result<Event, Error>>,
}

#[derive(Debug)]
pub enum Event {
    /// A token can split a UTF-8 code point.
    Piece(Vec<u8>),
    Finished(Box<Metrics>),
}

pub struct Response {
    rx: mpsc::Receiver<Result<Event, Error>>,
    cancel: Arc<AtomicBool>,
    done: bool,
}

impl Response {
    /// Returns one terminal Finished or error, then None.
    pub async fn recv(&mut self) -> Option<Result<Event, Error>> {
        if self.done {
            return None;
        }
        let item = self
            .rx
            .recv()
            .await
            .unwrap_or(Err(Error::Stopped("inference worker exited")));
        self.done = !matches!(item, Ok(Event::Piece(_)));
        Some(item)
    }
}

impl Drop for Response {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.rx.close();
    }
}

impl Engine {
    /// Loading and all model computation run outside the async executor.
    /// Dropping all handles closes admission. Outstanding responses may finish.
    pub async fn open(
        path: impl Into<PathBuf>,
        config: Config,
        kernels: Kernels,
    ) -> Result<Self, Error> {
        let path = path.into();
        let (jobs, mut queue) = mpsc::channel::<Job>(PENDING);
        let (ready, loaded) = oneshot::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        // Dropping the open future must also stop an in-progress file scan.
        let _cancel_on_drop = CancelOpen(cancel.clone());
        std::thread::Builder::new()
            .name("ml2-inference".into())
            .spawn(move || {
                let mut session = match Session::open_cancellable(path, config, kernels, &cancel) {
                    Ok(session) => session,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                while let Some(job) = queue.blocking_recv() {
                    if job.output.is_closed() {
                        continue;
                    }
                    let input = if job.chat {
                        Input::Chat(&job.text)
                    } else {
                        Input::Completion(&job.text)
                    };
                    let result = session.generate(input, job.limit, &job.cancel, |bytes| {
                        job.output
                            .blocking_send(Ok(Event::Piece(bytes.to_vec())))
                            .is_ok()
                    });
                    let _ = job
                        .output
                        .blocking_send(result.map(|m| Event::Finished(Box::new(m))));
                }
            })
            .map_err(|e| Error::Model(e.to_string()))?;
        loaded
            .await
            .map_err(|_| Error::Stopped("worker exited during load"))??;
        Ok(Self { jobs })
    }

    /// Admission is nonblocking. Consume or drop the current response before
    /// waiting on another response from this single-sequence engine.
    pub fn submit(&self, input: Input<'_>, limit: usize) -> Result<Response, Error> {
        let (text, chat) = match input {
            Input::Chat(t) => (t, true),
            Input::Completion(t) => (t, false),
        };
        if text.is_empty() || text.len() > 1 << 20 || limit == 0 {
            return Err(Error::Invalid("invalid prompt length or output budget"));
        }
        let permit = self.jobs.try_reserve().map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => Error::Stopped("inference queue full"),
            mpsc::error::TrySendError::Closed(_) => Error::Stopped("inference worker exited"),
        })?;
        let (output, rx) = mpsc::channel(PIECES);
        let cancel = Arc::new(AtomicBool::new(false));
        permit.send(Job {
            text: text.to_owned(),
            chat,
            limit,
            cancel: cancel.clone(),
            output,
        });
        Ok(Response {
            rx,
            cancel,
            done: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn bounded_queue_and_cancellation() {
        let (jobs, mut rx) = mpsc::channel(PENDING);
        let engine = Engine { jobs };
        let submit = || engine.submit(Input::Completion("test"), 1);
        let first = submit().unwrap();
        let _second = submit().unwrap();
        assert!(matches!(
            submit(),
            Err(Error::Stopped("inference queue full"))
        ));
        let job = rx.recv().await.unwrap();
        for _ in 0..PIECES {
            job.output.try_send(Ok(Event::Piece(vec![42]))).unwrap();
        }
        assert!(job.output.try_send(Ok(Event::Piece(vec![]))).is_err());
        drop(first);
        assert!(job.cancel.load(Ordering::Relaxed));
        assert!(job.output.is_closed());
    }
}
