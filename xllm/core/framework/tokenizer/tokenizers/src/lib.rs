// copied from https://github.com/mlc-ai/tokenizers-cpp/blob/v0.1.1/rust/src/lib.rs

// A simple C wrapper of tokenzier library
use std::{collections::HashMap, str::FromStr};
use std::fs;
use std::ffi::{c_char, CStr};
use std::io;
use tokenizers::tokenizer::{Tokenizer, NormalizedString, Normalizer};

pub struct TokenizerWrapper {
    tokenizer: Tokenizer,
    segment_cache: Option<segment_cache::SegmentCache>,
    decode_str: String,
    id_to_token_result: String,
}

pub type Vocab = HashMap<String, u32>;
pub type Merges = Vec<(String, String)>;

#[repr(C)]
pub struct TokenizerEncodeResult {
    token_ids: *mut u32,
    len: usize,
}

fn read_file_as_u8(path: &str) -> Result<Vec<u8>, io::Error> {
    fs::read(path)
}

impl TokenizerWrapper {
    pub fn from_str(json: &str) -> TokenizerWrapper {
        let mut tokenizer: Tokenizer = Tokenizer::from_str(json).unwrap().into();
        // `tokenizer.json` may contain export-time truncation/padding policies
        // (for example a fixed `max_length` / `pad_to` value from an offline
        // preprocessing or calibration pipeline). xllm uses this tokenizer for
        // online serving, where prompt length, padding, and batching are
        // controlled by the server/runtime instead of by HuggingFace tokenizer
        // defaults embedded in model artifacts.
        //
        // Clearing these policies avoids silently truncating prompts or padding
        // every request to a fixed length when loading tokenizer.json from such
        // exports.
        //
        // Behavior change / risk:
        // - tokenization here may differ from raw HuggingFace `Tokenizer` behavior
        //   for models whose tokenizer.json intentionally embeds truncation or
        //   padding settings;
        // - workflows that rely on tokenizer-level fixed-length preprocessing
        //   should apply truncation/padding explicitly outside xllm.
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).unwrap();
        let segment_cache = segment_cache::SegmentCache::supports(&tokenizer)
            .then(segment_cache::SegmentCache::default);
        TokenizerWrapper {
            tokenizer,
            segment_cache,
            decode_str: String::new(),
            id_to_token_result: String::new(),
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_new_from_str(input_cstr: *const u8, len: usize) -> *mut TokenizerWrapper {
    unsafe {
        let json = &String::from_utf8_lossy(std::slice::from_raw_parts(input_cstr, len));
        return Box::into_raw(Box::new(TokenizerWrapper::from_str(json)));
    }
}

#[no_mangle]
extern "C" fn tokenizers_new_from_path(path: *const c_char) -> *mut TokenizerWrapper {
    let c_str = unsafe { CStr::from_ptr(path) };
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => panic!("Failed to convert C path string to Rust string"),
    };

    match read_file_as_u8(path_str) {
        Ok(bytes) => {
            return tokenizers_new_from_str(bytes.as_ptr(), bytes.len());
        }
        Err(_) => {
            panic!("Failed to read tokenizer file.");
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_encode(
    handle: *mut TokenizerWrapper,
    input_cstr: *const u8,
    len: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) {
    unsafe {
        let input_data = std::str::from_utf8(std::slice::from_raw_parts(input_cstr, len)).unwrap();
        let tokenizer = &(*handle).tokenizer;
        let add_special_tokens = add_special_tokens != 0;
        let encoded = if let Some(cache) = &(*handle).segment_cache {
            cache
                .encode(tokenizer, input_data, add_special_tokens)
                .unwrap()
        } else {
            tokenizer
                .encode(input_data, add_special_tokens)
                .unwrap()
                .get_ids()
                .to_vec()
        };
        let len = encoded.len();
        *out_result = TokenizerEncodeResult {
            token_ids: Box::into_raw(encoded.into_boxed_slice()) as *mut u32,
            len: len,
        };
    }
}

#[no_mangle]
extern "C" fn tokenizers_encode_batch(
    handle: *mut TokenizerWrapper,
    input_cstr: *const *const u8,
    input_len: *const usize,
    num_seqs: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) {
    unsafe {
        let input_data = (0..num_seqs)
            .map(|i| {
                std::str::from_utf8(std::slice::from_raw_parts(
                    *input_cstr.offset(i as isize),
                    *input_len.offset(i as isize),
                ))
                .unwrap()
            })
            .collect::<Vec<&str>>();
        let encoded_batch = (*handle)
            .tokenizer
            .encode_batch(input_data, add_special_tokens != 0)
            .unwrap();
        for (i, encoded) in encoded_batch.into_iter().enumerate() {
            let ids = encoded.get_ids().to_vec();
            let len = ids.len();
            let result = TokenizerEncodeResult {
                token_ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
                len: len,
            };
            *out_result.offset(i as isize) = result;
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_free_encode_results(results: *mut TokenizerEncodeResult, num_seqs: usize) {
    unsafe {
        let slice = std::slice::from_raw_parts_mut(results, num_seqs);
        for result in &mut *slice {
            drop(Box::from_raw(std::slice::from_raw_parts_mut(result.token_ids, result.len)));
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode(
    handle: *mut TokenizerWrapper,
    input_ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
    out_cstr: *mut *mut u8,
    out_len: *mut usize,
) {
    unsafe {
        let input_data = std::slice::from_raw_parts(input_ids, len);
        let decoded = (*handle)
            .tokenizer
            .decode(input_data, skip_special_tokens != 0)
            .unwrap();
        let buffer = &mut (*handle).decode_str;
        *buffer = decoded;
        *out_cstr = buffer.as_mut_ptr();
        *out_len = buffer.len();
    }
}

#[no_mangle]
extern "C" fn tokenizers_free(wrapper: *mut TokenizerWrapper) {
    unsafe {
        drop(Box::from_raw(wrapper));
    }
}

#[no_mangle]
extern "C" fn tokenizers_get_vocab_size(handle: *mut TokenizerWrapper, size: *mut usize) {
    unsafe {
        *size = (*handle).tokenizer.get_vocab_size(true);
    }
}

#[no_mangle]
extern "C" fn tokenizers_id_to_token(
    handle: *mut TokenizerWrapper,
    id: u32,
    out_cstr: *mut *mut u8,
    out_len: *mut usize,
) {
    unsafe {
        let str = (*handle).tokenizer.id_to_token(id);
        (*handle).id_to_token_result = match str {
            Some(s) => s,
            None => String::from(""),
        };

        *out_cstr = (*handle).id_to_token_result.as_mut_ptr();
        *out_len = (&(*handle).id_to_token_result).len();
    }
}

#[no_mangle]
extern "C" fn tokenizers_token_to_id(
    handle: *mut TokenizerWrapper,
    token: *const u8,
    len: usize,
    out_id: *mut i32,
) {
    unsafe {
        let token: &str = &String::from_utf8_lossy(std::slice::from_raw_parts(token, len));
        let id = (*handle).tokenizer.token_to_id(token);
        *out_id = match id {
            Some(id) => id as i32,
            None => -1,
        };
    }
}

// Apply the tokenizer's configured normalizer without encoding or adding tokens.
#[no_mangle]
extern "C" fn tokenizers_normalize(
    handle: *mut TokenizerWrapper,
    data: *const u8,
    len: usize,
    out_data: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        *out_data = std::ptr::null();
        *out_len = 0;
        let buffer = &mut (*handle).decode_str;
        buffer.clear();
        let text = match std::str::from_utf8(std::slice::from_raw_parts(data, len)) {
            Ok(text) => text,
            Err(_) => return 1,
        };
        let mut normalized = NormalizedString::from(text);
        if let Some(normalizer) = (*handle).tokenizer.get_normalizer() {
            match normalizer.normalize(&mut normalized) {
                Ok(()) => {}
                Err(_) => return 2,
            }
        }
        *buffer = normalized.get().to_owned();
        *out_data = buffer.as_ptr();
        *out_len = buffer.len();
        0
    }
}

#[cfg(test)]
mod normalize_tests {
    use super::*;

    fn tokenizer() -> TokenizerWrapper {
        TokenizerWrapper::from_str(
            r#"{"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":{"type":"Sequence","normalizers":[
              {"type":"Lowercase"},{"type":"Strip","strip_left":true,"strip_right":true}]},
            "pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
        )
    }

    #[test]
    fn normalizes_without_encoding() {
        let mut wrapper = tokenizer();
        let text = "  ÉCOLE  ";
        let mut data = std::ptr::null();
        let mut len = 0;
        assert_eq!(
            tokenizers_normalize(
                &mut wrapper,
                text.as_ptr(),
                text.len(),
                &mut data,
                &mut len,
            ),
            0
        );
        assert_eq!(
            unsafe { std::slice::from_raw_parts(data, len) },
            "école".as_bytes()
        );
    }

    #[test]
    fn empty_normalized_result_is_success() {
        let mut wrapper = tokenizer();
        let text = "  ";
        let mut data = std::ptr::null();
        let mut len = 99;
        assert_eq!(
            tokenizers_normalize(
                &mut wrapper,
                text.as_ptr(),
                text.len(),
                &mut data,
                &mut len,
            ),
            0
        );
        assert!(!data.is_null());
        assert_eq!(len, 0);
    }

    #[test]
    fn invalid_utf8_clears_previous_output() {
        let mut wrapper = tokenizer();
        let mut data = std::ptr::null();
        let mut len = 0;
        assert_eq!(
            tokenizers_normalize(&mut wrapper, b"OK".as_ptr(), 2, &mut data, &mut len),
            0
        );
        assert_eq!(len, 2);
        let invalid = [0xff];
        assert_eq!(
            tokenizers_normalize(
                &mut wrapper,
                invalid.as_ptr(),
                invalid.len(),
                &mut data,
                &mut len,
            ),
            1
        );
        assert!(data.is_null());
        assert_eq!(len, 0);
        assert!(wrapper.decode_str.is_empty());
    }
}

mod segment_cache {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use tokenizers::models::ModelWrapper;
    use tokenizers::pre_tokenizers::PreTokenizerWrapper;
    use tokenizers::processors::PostProcessorWrapper;
    use tokenizers::{
        Model, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer,
    };

    const MIN_REUSABLE_BYTES: usize = 1024;
    const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;

    pub struct SegmentCache {
        max_bytes: usize,
        state: Mutex<CacheState>,
    }

    impl Default for SegmentCache {
        fn default() -> Self {
            Self {
                max_bytes: MAX_CACHE_BYTES,
                state: Mutex::new(CacheState::default()),
            }
        }
    }

    struct LruNode {
        key: Arc<str>,
        value: Arc<[u32]>,
        bytes: usize,
        prev: Option<usize>,
        next: Option<usize>,
    }

    #[derive(Default)]
    struct CacheState {
        entries: HashMap<Arc<str>, usize>,
        nodes: Vec<Option<LruNode>>,
        free: Vec<usize>,
        head: Option<usize>,
        tail: Option<usize>,
        bytes: usize,
        #[cfg(test)]
        hits: usize,
        #[cfg(test)]
        misses: usize,
        #[cfg(test)]
        inserted_bytes: usize,
    }

    impl CacheState {
        fn move_to_tail(&mut self, idx: usize) {
            if self.tail == Some(idx) {
                return;
            }
            let (prev, next) = {
                let node = self.nodes[idx].as_ref().expect("valid LRU node");
                (node.prev, node.next)
            };
            if let Some(prev_idx) = prev {
                self.nodes[prev_idx]
                    .as_mut()
                    .expect("valid previous LRU node")
                    .next = next;
            } else {
                self.head = next;
            }
            if let Some(next_idx) = next {
                self.nodes[next_idx]
                    .as_mut()
                    .expect("valid next LRU node")
                    .prev = prev;
            }
            let old_tail = self.tail;
            if let Some(tail_idx) = old_tail {
                self.nodes[tail_idx]
                    .as_mut()
                    .expect("valid tail LRU node")
                    .next = Some(idx);
            } else {
                self.head = Some(idx);
            }
            let node = self.nodes[idx].as_mut().expect("valid LRU node");
            node.prev = old_tail;
            node.next = None;
            self.tail = Some(idx);
        }

        fn pop_head(&mut self) -> Option<LruNode> {
            let idx = self.head?;
            let node = self.nodes[idx].take().expect("valid head LRU node");
            self.head = node.next;
            if let Some(head_idx) = self.head {
                self.nodes[head_idx]
                    .as_mut()
                    .expect("valid new head LRU node")
                    .prev = None;
            } else {
                self.tail = None;
            }
            self.entries.remove(&node.key);
            self.bytes -= node.bytes;
            self.free.push(idx);
            Some(node)
        }

        fn insert_at_tail(&mut self, key: Arc<str>, value: Arc<[u32]>, bytes: usize) {
            let idx = match self.free.pop() {
                Some(free_idx) => free_idx,
                None => {
                    let new_idx = self.nodes.len();
                    self.nodes.push(None);
                    new_idx
                }
            };
            let old_tail = self.tail;
            if let Some(tail_idx) = old_tail {
                self.nodes[tail_idx]
                    .as_mut()
                    .expect("valid tail LRU node")
                    .next = Some(idx);
            } else {
                self.head = Some(idx);
            }
            self.nodes[idx] = Some(LruNode {
                key: key.clone(),
                value,
                bytes,
                prev: old_tail,
                next: None,
            });
            self.entries.insert(key, idx);
            self.tail = Some(idx);
            self.bytes += bytes;
            #[cfg(test)]
            {
                self.inserted_bytes += bytes;
            }
        }
    }

    fn entry_bytes(text: &str, ids: &[u32]) -> usize {
        text.len() + std::mem::size_of_val(ids)
    }

    impl SegmentCache {
        #[cfg(test)]
        fn with_max_bytes(max_bytes: usize) -> Self {
            Self {
                max_bytes,
                state: Mutex::new(CacheState::default()),
            }
        }

        pub fn supports(tokenizer: &Tokenizer) -> bool {
            let ModelWrapper::BPE(model) = tokenizer.get_model() else {
                return false;
            };
            let Some(PreTokenizerWrapper::Sequence(sequence)) = tokenizer.get_pre_tokenizer()
            else {
                return false;
            };
            // For these pre-tokenizers every transformation is local to one normalized split.
            // ByteLevel postprocessing only adjusts offsets and sequence labels.
            model.dropout.unwrap_or(0.0) == 0.0
                && tokenizer.get_padding().is_none()
                && tokenizer.get_truncation().is_none()
                && matches!(
                    tokenizer.get_post_processor(),
                    Some(PostProcessorWrapper::ByteLevel(_))
                )
                && matches!(
                    sequence.as_ref(),
                    [
                        PreTokenizerWrapper::Split(_),
                        PreTokenizerWrapper::Split(_),
                        PreTokenizerWrapper::Split(_),
                        PreTokenizerWrapper::ByteLevel(_)
                    ]
                )
        }

        pub fn encode(
            &self,
            tokenizer: &Tokenizer,
            input: &str,
            add_special_tokens: bool,
        ) -> tokenizers::Result<Vec<u32>> {
            if input.len() < MIN_REUSABLE_BYTES || !Self::supports(tokenizer) {
                return Ok(tokenizer
                    .encode(input, add_special_tokens)?
                    .get_ids()
                    .to_vec());
            }
            let pre_tokenizer = tokenizer
                .get_pre_tokenizer()
                .expect("checked pre-tokenizer");
            let extracted = tokenizer
                .get_added_vocabulary()
                .extract_and_normalize(tokenizer.get_normalizer(), input);
            let mut ids = Vec::new();
            for (text, _, added_tokens) in
                extracted.get_splits(OffsetReferential::Normalized, OffsetType::None)
            {
                if let Some(tokens) = added_tokens {
                    ids.extend(tokens.iter().map(|token| token.id));
                    continue;
                }
                if text.len() >= MIN_REUSABLE_BYTES {
                    let known = {
                        let mut state = self.state.lock().unwrap();
                        if let Some(&idx) = state.entries.get::<str>(text) {
                            #[cfg(test)]
                            {
                                state.hits += 1;
                            }
                            state.move_to_tail(idx);
                            Some(
                                state.nodes[idx]
                                    .as_ref()
                                    .expect("entry points to valid LRU node")
                                    .value
                                    .clone(),
                            )
                        } else {
                            #[cfg(test)]
                            {
                                state.misses += 1;
                            }
                            None
                        }
                    };
                    if let Some(known) = known {
                        ids.extend_from_slice(known.as_ref());
                        continue;
                    }
                }
                let mut split = PreTokenizedString::from(text);
                pre_tokenizer.pre_tokenize(&mut split)?;
                split.tokenize(|normalized| tokenizer.get_model().tokenize(normalized.get()))?;
                let encoding = split.into_encoding(None, 0, OffsetType::None)?;
                let tokens = encoding.get_ids();
                ids.extend_from_slice(tokens);
                let bytes = entry_bytes(text, tokens);
                if text.len() >= MIN_REUSABLE_BYTES && bytes <= self.max_bytes {
                    // Encode outside the lock. Recheck for another encoder's insert
                    // before adding an entry or accounting its bytes.
                    let mut state = self.state.lock().unwrap();
                    if let Some(&idx) = state.entries.get::<str>(text) {
                        state.move_to_tail(idx);
                        continue;
                    }
                    while state.bytes + bytes > self.max_bytes {
                        state.pop_head().expect("cache bytes tracked by entries");
                    }
                    let key: Arc<str> = Arc::from(text);
                    state.insert_at_tail(key, Arc::from(tokens), bytes);
                }
            }
            Ok(ids)
        }

        #[cfg(test)]
        fn cached_entry_count(&self) -> usize {
            self.state.lock().unwrap().entries.len()
        }

        #[cfg(test)]
        fn stats(&self) -> (usize, usize) {
            let state = self.state.lock().unwrap();
            (state.hits, state.misses)
        }

        #[cfg(test)]
        fn cached_bytes(&self) -> usize {
            self.state.lock().unwrap().bytes
        }

        #[cfg(test)]
        fn inserted_bytes(&self) -> usize {
            self.state.lock().unwrap().inserted_bytes
        }

        #[cfg(test)]
        fn seed_bytes(&self, bytes: usize) {
            let mut state = self.state.lock().unwrap();
            let key: Arc<str> = Arc::from(format!(
                "__segment_cache_seed_{}",
                state.nodes.len()
            ));
            state.insert_at_tail(key, Arc::from(Vec::<u32>::new()), bytes);
        }

    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::str::FromStr;
        use std::time::Instant;

        fn build_dsv41_like_tokenizer(add_prefix_space: bool, normalizer_json: &str) -> Tokenizer {
            let json = format!(
                r#"{{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {{"id": 0, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 1, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
  ],
  "normalizer": {normalizer_json},
  "pre_tokenizer": {{
    "type": "Sequence",
    "pretokenizers": [
      {{"type": "Split", "pattern": {{"Regex": "[0-9]{{1,3}}"}}, "behavior": "Isolated", "invert": false}},
      {{"type": "Split", "pattern": {{"Regex": "[!?.]+"}}, "behavior": "Isolated", "invert": false}},
      {{"type": "Split", "pattern": {{"Regex": "\\s+"}}, "behavior": "Isolated", "invert": false}},
      {{"type": "ByteLevel", "add_prefix_space": {add_prefix_space}, "trim_offsets": true, "use_regex": true}}
    ]
  }},
  "post_processor": {{
    "type": "ByteLevel",
    "add_prefix_space": {add_prefix_space},
    "trim_offsets": true,
    "use_regex": true
  }},
  "decoder": {{
    "type": "ByteLevel",
    "add_prefix_space": {add_prefix_space},
    "trim_offsets": true,
    "use_regex": true
  }},
  "model": {{
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "vocab": {{
      "<｜User｜>": 0,
      "<｜Assistant｜>": 1,
      "Ġ": 2,
      "h": 3,
      "e": 4,
      "l": 5,
      "o": 6,
      "w": 7,
      "r": 8,
      "d": 9,
      "1": 10,
      "2": 11,
      "!": 12,
      "he": 13,
      "ll": 14,
      "wo": 15,
      "rl": 16,
      "Ġwo": 17,
      "Ġhe": 18,
      "E": 19,
      "3": 20,
      "s": 21,
      "t": 22
    }},
    "merges": ["h e", "l l", "w o", "r l", "Ġ wo", "Ġ he"]
  }}
}}"#
            );
            Tokenizer::from_str(&json).unwrap().into()
        }

        #[test]
        fn supports_matches_dsv41_pipeline_only() {
            let supported = build_dsv41_like_tokenizer(false, "null");
            assert!(SegmentCache::supports(&supported));

            let with_normalizer = build_dsv41_like_tokenizer(
                true,
                r#"{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Lowercase"}]}"#,
            );
            assert!(SegmentCache::supports(&with_normalizer));

            let unsupported_json = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
}"#;
            let unsupported: Tokenizer = Tokenizer::from_str(unsupported_json).unwrap().into();
            assert!(!SegmentCache::supports(&unsupported));
        }

        #[test]
        fn segment_cache_matches_native_encode_and_reuses_entries() {
            for (add_prefix_space, normalizer_json) in [
                (false, "null"),
                (
                    true,
                    r#"{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Lowercase"}]}"#,
                ),
            ] {
                let tokenizer = build_dsv41_like_tokenizer(add_prefix_space, normalizer_json);
                let cache = SegmentCache::default();

                let short = "<｜User｜>hello 123 world!<｜Assistant｜>";
                let long_seg_a = "hello world 12! ".repeat(80);
                let long_seg_b = "world hello 21! ".repeat(80);
                let long_prompt = format!(
                    "<｜User｜>{long_seg_a}<｜Assistant｜>short<｜User｜>{long_seg_b}<｜Assistant｜>"
                );
                let repeat_prompt = format!(
                    "<｜User｜>{long_seg_b}<｜Assistant｜>{long_seg_a}<｜User｜>short"
                );

                for add_special in [false, true] {
                    for prompt in [short, long_prompt.as_str(), repeat_prompt.as_str()] {
                        let expected = tokenizer
                            .encode(prompt, add_special)
                            .unwrap()
                            .get_ids()
                            .to_vec();
                        let actual = cache.encode(&tokenizer, prompt, add_special).unwrap();
                        assert_eq!(actual, expected);
                    }
                }

                // Only the two >=1024-byte segments are cached; "short" stays uncached.
                assert_eq!(cache.cached_entry_count(), 2);

                let empty_after_tokens =
                    format!("<｜User｜><｜Assistant｜>{}", "hello ".repeat(200));
                assert_eq!(
                    cache.encode(&tokenizer, &empty_after_tokens, false).unwrap(),
                    tokenizer
                        .encode(empty_after_tokens.as_str(), false)
                        .unwrap()
                        .get_ids()
                        .to_vec()
                );
            }
        }

        #[test]
        fn hot_prefix_survives_lru_eviction_past_capacity() {
            let tokenizer = build_dsv41_like_tokenizer(false, "null");
            let hot_prefix = "hello world 12! ".repeat(80);
            assert!(hot_prefix.len() >= MIN_REUSABLE_BYTES);
            let small_cache = SegmentCache::with_max_bytes(16 * 1024);
            let small_warm_prompt = format!(
                "<｜User｜>{hot_prefix}<｜Assistant｜>{}",
                "world hello 21! ".repeat(128)
            );
            let small_expected = tokenizer
                .encode(small_warm_prompt.as_str(), false)
                .unwrap()
                .get_ids()
                .to_vec();
            assert_eq!(
                small_cache
                    .encode(&tokenizer, small_warm_prompt.as_str(), false)
                    .unwrap(),
                small_expected
            );
            let (small_warm_hits, small_warm_misses) = small_cache.stats();
            for round in 0..20 {
                let suffix = "world hello 21! ".repeat(129 + round);
                let prompt = format!("<｜User｜>{hot_prefix}<｜Assistant｜>{suffix}");
                let expected = tokenizer
                    .encode(prompt.as_str(), false)
                    .unwrap()
                    .get_ids()
                    .to_vec();
                assert_eq!(
                    small_cache.encode(&tokenizer, prompt.as_str(), false).unwrap(),
                    expected
                );
            }
            let (small_hits, small_misses) = small_cache.stats();
            assert_eq!(small_hits - small_warm_hits, 20);
            assert!(small_misses > small_warm_misses);
            assert!(small_cache.inserted_bytes() > 16 * 1024);
            assert!(small_cache.cached_bytes() <= 16 * 1024);

            let cache = SegmentCache::default();
            let start = Instant::now();
            let warm_prompt = format!(
                "<｜User｜>{hot_prefix}<｜Assistant｜>{}",
                "world hello 21! ".repeat(64)
            );
            let warm_expected = tokenizer
                .encode(warm_prompt.as_str(), false)
                .unwrap()
                .get_ids()
                .to_vec();
            assert_eq!(
                cache.encode(&tokenizer, warm_prompt.as_str(), false).unwrap(),
                warm_expected
            );
            let (warm_hits, warm_misses) = cache.stats();
            // Fill the real 16 MiB accounting budget with a test-only slab node
            // so debug tests can exercise capacity eviction without allocating
            // and tokenizing another 16 MiB of input. The varying long suffixes
            // below still go through the real encoder and cache insertion path.
            cache.seed_bytes(MAX_CACHE_BYTES - cache.cached_bytes() - 1);
            let rounds = 3;
            for round in 0..rounds {
                let suffix = "world hello 21! ".repeat(128 + round);
                let prompt = format!("<｜User｜>{hot_prefix}<｜Assistant｜>{suffix}");
                let expected = tokenizer
                    .encode(prompt.as_str(), false)
                    .unwrap()
                    .get_ids()
                    .to_vec();
                assert_eq!(
                    cache.encode(&tokenizer, prompt.as_str(), false).unwrap(),
                    expected
                );
            }
            let (hits, misses) = cache.stats();
            assert_eq!(hits - warm_hits, rounds);
            assert!(misses > warm_misses);
            assert!(cache.inserted_bytes() > MAX_CACHE_BYTES);
            assert!(cache.cached_bytes() <= MAX_CACHE_BYTES);
            println!(
                concat!(
                    "segment cache LRU max_bytes={} rounds={} ",
                    "hot_prefix_hit_rate={:.2}% encode_time={:?}"
                ),
                MAX_CACHE_BYTES,
                rounds,
                (hits - warm_hits) as f64 / rounds as f64 * 100.0,
                start.elapsed()
            );
        }
    }
}
