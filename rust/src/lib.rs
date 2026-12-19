// A simple C wrapper of tokenizer library
//
// OpenInfer fork (branch `openinfer`; see `third_party/VERSIONS.md` in the
// OpenInfer repository) — changes against upstream c586c52:
//   * No panic crosses the FFI. Every fallible entry point returns a status
//     (TOKENIZERS_OK / TOKENIZERS_ERR) and `tokenizers_last_error_message`
//     reports the message of the last failure on the calling thread.
//     `tokenizers_new_from_str` returns NULL on a malformed tokenizer.json.
//   * `tokenizers_encode` calls `encode_fast`, the exact call the Infire
//     reference makes when it encodes prompts.
//   * New `tokenizers_set_encode_special_tokens`: the reference keeps one
//     tokenizer with the flag on and one with it off.
//   * The handle is guarded by a mutex, so concurrent calls on one handle are
//     sound. The string out-parameters keep the upstream contract: read them
//     right after the matching call on the same thread, and serialise the
//     (call, read) pair when the handle is shared across threads.
use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::c_char;
use std::str::FromStr;
use std::sync::Mutex;

use ahash::AHashMap;
use serde_json::Value;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::tokenizer::Tokenizer;

pub type Vocab = AHashMap<String, u32>;
pub type Merges = Vec<(String, String)>;

/// Status codes returned by the fallible C entry points.
pub const TOKENIZERS_OK: i32 = 0;
pub const TOKENIZERS_ERR: i32 = 1;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = RefCell::new(None);
}

/// Records `error` for `tokenizers_last_error_message` and returns the
/// failure status.
fn set_last_error(error: String) -> i32 {
    LAST_ERROR.with(|slot| {
        // A message with an interior NUL degrades to a placeholder.
        *slot.borrow_mut() = CString::new(error)
            .or_else(|_| CString::new("tokenizer error (message contained a NUL)"))
            .ok();
    });
    TOKENIZERS_ERR
}

struct Inner {
    tokenizer: Tokenizer,
    decode_str: String,
    id_to_token_result: String,
}

pub struct TokenizerWrapper {
    inner: Mutex<Inner>,
}

impl TokenizerWrapper {
    fn wrap(tokenizer: Tokenizer) -> TokenizerWrapper {
        TokenizerWrapper {
            inner: Mutex::new(Inner {
                tokenizer,
                decode_str: String::new(),
                id_to_token_result: String::new(),
            }),
        }
    }

    pub fn from_str(json: &str) -> Result<TokenizerWrapper, String> {
        let tokenizer = match Tokenizer::from_str(json) {
            Ok(tokenizer) => tokenizer.into(),
            Err(error) => return Err(error.to_string()),
        };
        Ok(TokenizerWrapper::wrap(tokenizer))
    }

    pub fn byte_level_bpe_from_str(
        vocab: &str,
        merges: &str,
        added_tokens: &str,
    ) -> Result<TokenizerWrapper, String> {
        let vocab_json: Value = serde_json::from_str(vocab).map_err(|e| e.to_string())?;
        let mut vocab = ahash::AHashMap::new();
        match vocab_json {
            Value::Object(m) => {
                for (token, id) in m {
                    if let Value::Number(id) = id {
                        let id = id
                            .as_u64()
                            .ok_or_else(|| format!("non-integer vocab id for {token:?}"))?
                            as u32;
                        vocab.insert(token, id);
                    }
                }
            }
            _ => return Err("Invalid vocab.json file.".to_string()),
        };
        if !added_tokens.is_empty() {
            let added_tokens_json: Value =
                serde_json::from_str(added_tokens).map_err(|e| e.to_string())?;
            match added_tokens_json {
                Value::Object(m) => {
                    for (token, id) in m {
                        if let Value::Number(id) = id {
                            let id = id
                                .as_u64()
                                .ok_or_else(|| format!("non-integer added-token id for {token:?}"))?
                                as u32;
                            vocab.insert(token, id);
                        }
                    }
                }
                _ => return Err("Invalid added_tokens.json file.".to_string()),
            };
        }

        let merges = merges
            .lines()
            .filter(|line| !line.starts_with("#version"))
            .map(|line| {
                let parts = line.split(' ').collect::<Vec<_>>();
                if parts.len() != 2 {
                    return Err("Invalid merges.txt file.".to_string());
                }
                Ok((parts[0].to_string(), parts[1].to_string()))
            })
            .collect::<Result<Merges, String>>()?;
        let byte_level = ByteLevel::new(
            /*add_prefix_space=*/ false, /*trim_offsets=*/ false,
            /*use_regex=*/ false,
        );
        let mut tokenizer = Tokenizer::new(BPE::new(vocab, merges));
        tokenizer
            .with_pre_tokenizer(Some(byte_level))
            .with_decoder(Some(byte_level));
        Ok(TokenizerWrapper::wrap(tokenizer))
    }
}

impl Inner {
    fn encode(&mut self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        // The Infire reference encodes prompts with `encode_fast(text, false)`;
        // using the same entry point here makes the id sequences equal by
        // construction, not merely by expected equivalence with `encode`.
        let encoded = self
            .tokenizer
            .encode_fast(text, add_special_tokens)
            .map_err(|error| error.to_string())?;
        Ok(encoded.get_ids().to_vec())
    }

    fn encode_batch(
        &mut self,
        texts: &[&str],
        add_special_tokens: bool,
    ) -> Result<Vec<Vec<u32>>, String> {
        self.tokenizer
            .encode_batch(texts.to_vec(), add_special_tokens)
            .map_err(|error| error.to_string())
            .map(|results| {
                results
                    .into_iter()
                    .map(|encoded| encoded.get_ids().to_vec())
                    .collect()
            })
    }

    fn decode(&mut self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|error| error.to_string())
    }
}

#[repr(C)]
pub struct TokenizerEncodeResult {
    token_ids: *mut u32,
    len: usize,
}

/// Message of the last failed call on this thread, or NULL after a successful
/// one. The pointer stays valid until the next failing call on the same
/// thread; copy it out before calling further.
#[no_mangle]
pub extern "C" fn tokenizers_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(std::ptr::null(), |message| message.as_ptr())
    })
}

/// Creates a tokenizer from a `tokenizer.json` blob, or returns NULL (with the
/// reason in `tokenizers_last_error_message`).
#[no_mangle]
pub extern "C" fn tokenizers_new_from_str(input_cstr: *const u8, len: usize) -> *mut TokenizerWrapper {
    let json = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(input_cstr, len) });
    match TokenizerWrapper::from_str(&json) {
        Ok(wrapper) => Box::into_raw(Box::new(wrapper)),
        Err(error) => {
            set_last_error(error);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn byte_level_bpe_tokenizers_new_from_str(
    input_vocab_str: *const u8,
    len_vocab: usize,
    input_merges_str: *const u8,
    len_merges: usize,
    input_added_tokens_str: *const u8,
    len_added_tokens: usize,
) -> *mut TokenizerWrapper {
    let vocab =
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(input_vocab_str, len_vocab) });
    let merges =
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(input_merges_str, len_merges) });
    let added_tokens = String::from_utf8_lossy(unsafe {
        std::slice::from_raw_parts(input_added_tokens_str, len_added_tokens)
    });
    match TokenizerWrapper::byte_level_bpe_from_str(&vocab, &merges, &added_tokens) {
        Ok(wrapper) => Box::into_raw(Box::new(wrapper)),
        Err(error) => {
            set_last_error(error);
            std::ptr::null_mut()
        }
    }
}

/// Encodes `text`; on success writes `*out_result` (free it with
/// `tokenizers_free_encode_results`).
#[no_mangle]
pub extern "C" fn tokenizers_encode(
    handle: *mut TokenizerWrapper,
    input_cstr: *const u8,
    len: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) -> i32 {
    let input = match std::str::from_utf8(unsafe { std::slice::from_raw_parts(input_cstr, len) }) {
        Ok(input) => input,
        Err(error) => return set_last_error(format!("encode input is not valid UTF-8: {error}")),
    };
    let wrapper = unsafe { &*handle };
    let mut inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match inner.encode(input, add_special_tokens != 0) {
        Ok(ids) => {
            let len = ids.len();
            unsafe {
                *out_result = TokenizerEncodeResult {
                    token_ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
                    len,
                };
            }
            TOKENIZERS_OK
        }
        Err(error) => set_last_error(error),
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_encode_batch(
    handle: *mut TokenizerWrapper,
    input_cstr: *const *const u8,
    input_len: *const usize,
    num_seqs: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) -> i32 {
    let mut texts = Vec::with_capacity(num_seqs);
    for i in 0..num_seqs {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                *input_cstr.offset(i as isize),
                *input_len.offset(i as isize),
            )
        };
        match std::str::from_utf8(bytes) {
            Ok(text) => texts.push(text),
            Err(error) => {
                return set_last_error(format!("encode-batch input {i} is not valid UTF-8: {error}"))
            }
        }
    }
    let wrapper = unsafe { &*handle };
    let mut inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match inner.encode_batch(&texts, add_special_tokens != 0) {
        Ok(encoded_batch) => {
            for (i, ids) in encoded_batch.into_iter().enumerate() {
                let len = ids.len();
                unsafe {
                    *out_result.offset(i as isize) = TokenizerEncodeResult {
                        token_ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
                        len,
                    };
                }
            }
            TOKENIZERS_OK
        }
        Err(error) => set_last_error(error),
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_free_encode_results(results: *mut TokenizerEncodeResult, num_seqs: usize) {
    unsafe {
        let slice = std::slice::from_raw_parts_mut(results, num_seqs);
        for result in &mut *slice {
            drop(Box::from_raw(std::slice::from_raw_parts_mut(result.token_ids, result.len)));
        }
    }
}

/// Decodes `ids`; on success the text is read with `tokenizers_get_decode_str`.
#[no_mangle]
pub extern "C" fn tokenizers_decode(
    handle: *mut TokenizerWrapper,
    input_ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
) -> i32 {
    let input_ids = unsafe { std::slice::from_raw_parts(input_ids, len) };
    let wrapper = unsafe { &*handle };
    let mut inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match inner.decode(input_ids, skip_special_tokens != 0) {
        Ok(text) => {
            inner.decode_str = text;
            TOKENIZERS_OK
        }
        Err(error) => set_last_error(error),
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_get_decode_str(
    handle: *mut TokenizerWrapper,
    out_cstr: *mut *mut u8,
    out_len: *mut usize,
) {
    let wrapper = unsafe { &*handle };
    let mut inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    unsafe {
        *out_cstr = inner.decode_str.as_mut_ptr();
        *out_len = inner.decode_str.len();
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_free(wrapper: *mut TokenizerWrapper) {
    unsafe {
        drop(Box::from_raw(wrapper));
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_get_vocab_size(handle: *mut TokenizerWrapper, size: *mut usize) {
    let wrapper = unsafe { &*handle };
    let inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    unsafe {
        *size = inner.tokenizer.get_vocab_size(true);
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_id_to_token(
    handle: *mut TokenizerWrapper,
    id: u32,
    out_cstr: *mut *mut u8,
    out_len: *mut usize,
) {
    let wrapper = unsafe { &*handle };
    let mut inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    inner.id_to_token_result = inner.tokenizer.id_to_token(id).unwrap_or_default();
    unsafe {
        *out_cstr = inner.id_to_token_result.as_mut_ptr();
        *out_len = inner.id_to_token_result.len();
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_token_to_id(
    handle: *mut TokenizerWrapper,
    token: *const u8,
    len: usize,
    out_id: *mut i32,
) {
    let token: &str = &String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(token, len) });
    let wrapper = unsafe { &*handle };
    let inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let id = inner.tokenizer.token_to_id(token);
    unsafe {
        *out_id = match id {
            Some(id) => id as i32,
            None => -1,
        };
    }
}

/// Sets whether special added tokens are extracted from the input during
/// encoding. The crate default (off) extracts them atomically, which is what
/// prompt encoding needs; the Infire reference also keeps one tokenizer with
/// the flag on for its decode-side instance.
#[no_mangle]
pub extern "C" fn tokenizers_set_encode_special_tokens(
    handle: *mut TokenizerWrapper,
    value: i32,
) -> i32 {
    let wrapper = unsafe { &*handle };
    let mut inner = wrapper
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    inner.tokenizer.set_encode_special_tokens(value != 0);
    TOKENIZERS_OK
}
