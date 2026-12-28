use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

pub struct Task<T>(Receiver<Result<T, String>>);

impl<T: Send + 'static> Task<T> {
    pub fn start(
        name: &str,
        work: impl FnOnce() -> Result<T, String> + Send + 'static,
    ) -> Result<Self, String> {
        let (send, receive) = mpsc::channel();
        thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let _ = send.send(work());
            })
            .map_err(|error| format!("Could not start {name}: {error}"))?;
        Ok(Self(receive))
    }

    pub fn poll(&self) -> Option<Result<T, String>> {
        match self.0.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                Some(Err("The background task stopped unexpectedly.".into()))
            }
        }
    }
}
