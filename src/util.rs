use std::{
    path::PathBuf,
    sync::{OnceLock, RwLock},
};

use hf_hub::{HFClient, HFClientSync, HFError, split_id};

static TOKEN: OnceLock<RwLock<String>> = OnceLock::new();

/// Set the huggingface hub token to access "protected" models. See <https://huggingface.co/settings/tokens>
pub fn set_hf_token(token: &str) {
    let guard = TOKEN.get_or_init(|| RwLock::new(Default::default()));
    let mut data = guard.write().unwrap();
    *data = token.to_owned();
}

/// Download file from huggingface hub
pub fn download_file_hf_hub(repo: &str, file: &str) -> Result<PathBuf, HFError> {
    let token = TOKEN.get().map(|token| token.read().unwrap().to_owned());
    let mut builder = HFClient::builder();
    if let Some(token) = token {
        builder = builder.token(token);
    }
    let inner = builder.build()?;
    let client = HFClientSync::from_inner(inner)?;
    let (owner, name) = split_id(repo);
    client.model(owner, name).download_file().filename(file).send()
}
