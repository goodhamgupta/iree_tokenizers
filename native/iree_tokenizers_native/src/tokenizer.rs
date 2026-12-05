use std::{slice, sync::Mutex};

use rustler::{NifStruct, NifTaggedEnum, ResourceArc};
use serde_json::Value;

use crate::{
    error::{check_status, is_resource_exhausted, ErrorKind, Result, TokenizerError},
    ffi, sentencepiece,
    stream::{DecodeStreamResource, DecodeStreamState, EncodeStreamResource, EncodeStreamState},
};

const SUPPORTED_TIKTOKEN_ENCODINGS: [&str; 7] = [
    "cl100k_base",
    "o200k_base",
    "o200k_harmony",
    "r50k_base",
    "gpt2",
    "p50k_base",
    "p50k_edit",
];

pub struct TokenizerResource {
    pub(crate) ptr: *mut ffi::iree_tokenizer_t,
    pub(crate) model_type: String,
    pub(crate) decode_strategy: DecodeStrategy,
    pub(crate) stream_encode_strategy: StreamEncodeStrategy,
}

unsafe impl Send for TokenizerResource {}
unsafe impl Sync for TokenizerResource {}

impl Drop for TokenizerResource {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::iree_tokenizer_free(self.ptr) };
        }
    }
}

#[rustler::resource_impl]
impl rustler::Resource for TokenizerResource {}

#[derive(NifStruct)]
#[module = "IREE.Tokenizers.Tokenizer"]
pub struct Tokenizer {
    pub resource: ResourceArc<TokenizerResource>,
}

#[derive(NifStruct)]
#[module = "IREE.Tokenizers.Encoding"]
pub struct Encoding {
    pub ids: Vec<i32>,
    pub type_ids: Vec<u8>,
    pub offsets: Option<Vec<(u64, u64)>>,
    pub attention_mask: Vec<u8>,
    pub special_tokens_mask: Vec<u8>,
    pub tokens: Vec<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DecodeStrategy {
    Native,
    SentencePieceBpe,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StreamEncodeStrategy {
    Native,
    BufferedFinalize,
}

#[derive(NifTaggedEnum)]
pub enum EncodeOption {
    AddSpecialTokens(bool),
    TrackOffsets(bool),
    MaxChunkBytes(usize),
}

#[derive(NifTaggedEnum)]
pub enum DecodeOption {
    SkipSpecialTokens(bool),
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_from_buffer(buffer: rustler::Binary) -> Result<Tokenizer> {
    let buffer_slice = buffer.as_slice();
    let sanitized = sanitize_huggingface_json(buffer_slice);
    let json: &[u8] = sanitized.as_deref().unwrap_or(buffer_slice);
    let metadata = tokenizer_metadata_from_hf_json(json);
    let mut raw = std::ptr::null_mut();
    let status = unsafe {
        ffi::iree_tokenizer_from_huggingface_json(
            ffi::make_string_view(json),
            ffi::system_allocator(),
            &mut raw,
        )
    };
    check_status(status)?;

    tokenizer_from_raw(raw, metadata)
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_from_tiktoken_buffer(
    buffer: rustler::Binary,
    encoding: String,
) -> Result<Tokenizer> {
    let config = tiktoken_config_by_name(&encoding)?;
    let mut raw = std::ptr::null_mut();
    let status = unsafe {
        ffi::iree_tokenizer_from_tiktoken(
            ffi::make_string_view(buffer.as_slice()),
            config,
            ffi::system_allocator(),
            &mut raw,
        )
    };
    check_status(status)?;

    tokenizer_from_raw(raw, TokenizerMetadata::default())
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_from_sentencepiece_model(buffer: rustler::Binary) -> Result<Tokenizer> {
    let json = sentencepiece::model_to_tokenizer_json(buffer.as_slice())?;
    let metadata = tokenizer_metadata_from_hf_json(json.as_slice());
    let mut raw = std::ptr::null_mut();
    let status = unsafe {
        ffi::iree_tokenizer_from_huggingface_json(
            ffi::make_string_view(json.as_slice()),
            ffi::system_allocator(),
            &mut raw,
        )
    };
    check_status(status)?;

    tokenizer_from_raw(raw, metadata)
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_encode(
    tokenizer: Tokenizer,
    text: rustler::Binary,
    opts: Vec<EncodeOption>,
) -> Result<Encoding> {
    let options = parse_encode_options(opts);
    encode_impl(
        &tokenizer.resource,
        text.as_slice(),
        options.add_special_tokens,
        options.track_offsets,
    )
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_encode_batch(
    tokenizer: Tokenizer,
    texts: Vec<rustler::Binary>,
    opts: Vec<EncodeOption>,
) -> Result<Vec<Encoding>> {
    let options = parse_encode_options(opts);

    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let mut state_size = 0usize;
    check_status(unsafe {
        ffi::iree_tokenizer_encode_state_calculate_size(tokenizer.resource.ptr, &mut state_size)
    })?;

    let max_len = texts.iter().map(|item| item.len()).max().unwrap_or(0);
    let transform_size = ffi::transform_buffer_oneshot_size(max_len);
    let mut state_storage = vec![0u8; state_size];
    let mut transform_buffer = vec![0u8; transform_size];
    // Always request offsets internally so `encoding_metadata` can substitute
    // source text for UNK ids; only surface them to Elixir when the caller
    // asked for them. See the matching comment in `encode_impl`.
    let flags = encode_flags(options.add_special_tokens, true);

    let mut capacities: Vec<usize> = texts.iter().map(|item| item.len() / 2 + 16).collect();
    let mut ids_bufs: Vec<Vec<i32>> = capacities.iter().map(|&cap| vec![0; cap]).collect();
    let mut type_ids_bufs: Vec<Vec<u8>> = capacities.iter().map(|&cap| vec![0; cap]).collect();
    let mut offsets_bufs: Vec<Vec<ffi::iree_tokenizer_offset_t>> = capacities
        .iter()
        .map(|&cap| vec![ffi::iree_tokenizer_offset_t { start: 0, end: 0 }; cap])
        .collect();

    loop {
        let mut items: Vec<ffi::iree_tokenizer_encode_batch_item_t> = texts
            .iter()
            .enumerate()
            .map(|(index, text)| ffi::iree_tokenizer_encode_batch_item_t {
                text: ffi::make_string_view(text.as_slice()),
                text_pair: ffi::empty_string_view(),
                flags: 0,
                output: ffi::iree_tokenizer_token_output_t {
                    capacity: capacities[index],
                    token_ids: ids_bufs[index].as_mut_ptr(),
                    token_offsets: offsets_bufs[index].as_mut_ptr(),
                    type_ids: type_ids_bufs[index].as_mut_ptr(),
                },
                out_token_count: 0,
            })
            .collect();

        let status = unsafe {
            ffi::iree_tokenizer_encode_batch(
                tokenizer.resource.ptr,
                items.as_mut_ptr(),
                items.len(),
                flags,
                ffi::make_byte_span(&mut state_storage),
                ffi::make_byte_span(&mut transform_buffer),
                ffi::empty_offset_runs(),
            )
        };

        if is_resource_exhausted(status) {
            unsafe { ffi::iree_status_ignore(status) };
            for (index, text) in texts.iter().enumerate() {
                capacities[index] = capacities[index].max(text.len() + 64) * 2;
                ids_bufs[index] = vec![0; capacities[index]];
                type_ids_bufs[index] = vec![0; capacities[index]];
                offsets_bufs[index] =
                    vec![ffi::iree_tokenizer_offset_t { start: 0, end: 0 }; capacities[index]];
            }
            continue;
        }

        check_status(status)?;

        // Silent-truncation guard: see the comment in `encode_impl`. If any
        // item's output exactly fills its buffer and we still have headroom
        // below the worst-case upper bound, grow those items and retry.
        let suspected_truncation = items.iter().enumerate().any(|(index, item)| {
            item.out_token_count == capacities[index]
                && capacities[index] <= texts[index].len() + 16
        });

        if suspected_truncation {
            for (index, text) in texts.iter().enumerate() {
                if items[index].out_token_count == capacities[index]
                    && capacities[index] <= text.len() + 16
                {
                    capacities[index] = capacities[index].max(text.len() + 64) * 2;
                    ids_bufs[index] = vec![0; capacities[index]];
                    type_ids_bufs[index] = vec![0; capacities[index]];
                    offsets_bufs[index] =
                        vec![ffi::iree_tokenizer_offset_t { start: 0, end: 0 }; capacities[index]];
                }
            }
            continue;
        }

        let encodings = items
            .into_iter()
            .enumerate()
            .map(|(index, item)| {
                ids_bufs[index].truncate(item.out_token_count);
                type_ids_bufs[index].truncate(item.out_token_count);
                offsets_bufs[index].truncate(item.out_token_count);

                let (special_tokens_mask, tokens) = encoding_metadata(
                    &tokenizer.resource,
                    &ids_bufs[index],
                    texts[index].as_slice(),
                    &offsets_bufs[index],
                );

                let returned_offsets = if options.track_offsets {
                    Some(
                        offsets_bufs[index]
                            .iter()
                            .map(|offset| (offset.start as u64, offset.end as u64))
                            .collect(),
                    )
                } else {
                    None
                };

                Encoding {
                    ids: std::mem::take(&mut ids_bufs[index]),
                    type_ids: std::mem::take(&mut type_ids_bufs[index]),
                    offsets: returned_offsets,
                    attention_mask: vec![1; item.out_token_count],
                    special_tokens_mask,
                    tokens,
                }
            })
            .collect();

        return Ok(encodings);
    }
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_decode(
    tokenizer: Tokenizer,
    ids: Vec<i32>,
    opts: Vec<DecodeOption>,
) -> Result<String> {
    let options = parse_decode_options(opts);
    match tokenizer.resource.decode_strategy {
        DecodeStrategy::Native => {
            decode_impl(&tokenizer.resource, &ids, options.skip_special_tokens)
        }
        DecodeStrategy::SentencePieceBpe => {
            decode_sentencepiece_bpe(&tokenizer.resource, &ids, options.skip_special_tokens)
        }
    }
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_decode_batch(
    tokenizer: Tokenizer,
    batch_ids: Vec<Vec<i32>>,
    opts: Vec<DecodeOption>,
) -> Result<Vec<String>> {
    let options = parse_decode_options(opts);

    if batch_ids.is_empty() {
        return Ok(Vec::new());
    }

    if tokenizer.resource.decode_strategy == DecodeStrategy::SentencePieceBpe {
        return batch_ids
            .iter()
            .map(|ids| {
                decode_sentencepiece_bpe(&tokenizer.resource, ids, options.skip_special_tokens)
            })
            .collect();
    }

    let mut state_size = 0usize;
    check_status(unsafe {
        ffi::iree_tokenizer_decode_state_calculate_size(tokenizer.resource.ptr, &mut state_size)
    })?;

    let mut state_storage = vec![0u8; state_size];
    let flags = decode_flags(options.skip_special_tokens);
    let mut capacities: Vec<usize> = batch_ids.iter().map(|ids| ids.len() * 8 + 128).collect();
    let mut output_bufs: Vec<Vec<u8>> = capacities.iter().map(|&cap| vec![0; cap]).collect();

    loop {
        let mut items: Vec<ffi::iree_tokenizer_decode_batch_item_t> = batch_ids
            .iter()
            .enumerate()
            .map(|(index, ids)| ffi::iree_tokenizer_decode_batch_item_t {
                tokens: ffi::iree_tokenizer_token_id_list_t {
                    count: ids.len(),
                    values: ids.as_ptr(),
                },
                text_output: ffi::make_mutable_string_view(&mut output_bufs[index]),
                out_text_length: 0,
            })
            .collect();

        let status = unsafe {
            ffi::iree_tokenizer_decode_batch(
                tokenizer.resource.ptr,
                items.as_mut_ptr(),
                items.len(),
                flags,
                ffi::make_byte_span(&mut state_storage),
            )
        };

        if is_resource_exhausted(status) {
            unsafe { ffi::iree_status_ignore(status) };
            for (index, ids) in batch_ids.iter().enumerate() {
                capacities[index] = capacities[index].max(ids.len() * 16 + 256) * 2;
                output_bufs[index] = vec![0; capacities[index]];
            }
            continue;
        }

        check_status(status)?;

        let mut results = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            results.push(
                String::from_utf8(output_bufs[index][..item.out_text_length].to_vec()).map_err(
                    |err| {
                        TokenizerError::new(
                            ErrorKind::Internal,
                            format!("invalid UTF-8 in decode batch output: {err}"),
                        )
                    },
                )?,
            );
        }
        return Ok(results);
    }
}

// Variant of `tokenizer_decode_batch` that reads token ids from a list of
// pre-packed `u32` little-endian binaries. Avoids cons-cell traversal of
// `Vec<Vec<i32>>`, which is highly heap-layout sensitive (4–6× slowdowns
// observed when callers' input lists are scattered across a fragmented BEAM
// process heap, e.g. immediately after an `encode_batch` call).
#[rustler::nif(schedule = "DirtyCpu")]
pub fn tokenizer_decode_batch_u32<'a>(
    tokenizer: Tokenizer,
    batch_ids: Vec<rustler::Binary<'a>>,
    opts: Vec<DecodeOption>,
) -> Result<Vec<String>> {
    let options = parse_decode_options(opts);

    if batch_ids.is_empty() {
        return Ok(Vec::new());
    }

    for (index, bin) in batch_ids.iter().enumerate() {
        if bin.as_slice().len() % 4 != 0 {
            return Err(TokenizerError::new(
                ErrorKind::InvalidArgument,
                format!(
                    "decode_batch_u32 input {} length {} is not a multiple of 4",
                    index,
                    bin.as_slice().len()
                ),
            ));
        }
    }

    let lens: Vec<usize> = batch_ids.iter().map(|b| b.as_slice().len() / 4).collect();

    // Reinterpret each binary as &[i32]. BEAM binaries are word-aligned and
    // every architecture we ship (x86_64, aarch64) is little-endian and
    // tolerates 4-byte unaligned loads, so the cast is sound.
    let id_slices: Vec<&[i32]> = batch_ids
        .iter()
        .map(|bin| {
            let bytes = bin.as_slice();
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i32, bytes.len() / 4) }
        })
        .collect();

    if tokenizer.resource.decode_strategy == DecodeStrategy::SentencePieceBpe {
        return id_slices
            .iter()
            .map(|ids| {
                decode_sentencepiece_bpe(&tokenizer.resource, ids, options.skip_special_tokens)
            })
            .collect();
    }

    let mut state_size = 0usize;
    check_status(unsafe {
        ffi::iree_tokenizer_decode_state_calculate_size(tokenizer.resource.ptr, &mut state_size)
    })?;

    let mut state_storage = vec![0u8; state_size];
    let flags = decode_flags(options.skip_special_tokens);
    let mut capacities: Vec<usize> = lens.iter().map(|&n| n * 8 + 128).collect();
    let mut output_bufs: Vec<Vec<u8>> = capacities.iter().map(|&cap| vec![0; cap]).collect();

    loop {
        let mut items: Vec<ffi::iree_tokenizer_decode_batch_item_t> = id_slices
            .iter()
            .enumerate()
            .map(|(index, ids)| ffi::iree_tokenizer_decode_batch_item_t {
                tokens: ffi::iree_tokenizer_token_id_list_t {
                    count: ids.len(),
                    values: ids.as_ptr(),
                },
                text_output: ffi::make_mutable_string_view(&mut output_bufs[index]),
                out_text_length: 0,
            })
            .collect();

        let status = unsafe {
            ffi::iree_tokenizer_decode_batch(
                tokenizer.resource.ptr,
                items.as_mut_ptr(),
                items.len(),
                flags,
                ffi::make_byte_span(&mut state_storage),
            )
        };

        if is_resource_exhausted(status) {
            unsafe { ffi::iree_status_ignore(status) };
            for (index, &len) in lens.iter().enumerate() {
                capacities[index] = capacities[index].max(len * 16 + 256) * 2;
                output_bufs[index] = vec![0; capacities[index]];
            }
            continue;
        }

        check_status(status)?;

        let mut results = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            results.push(
                String::from_utf8(output_bufs[index][..item.out_text_length].to_vec()).map_err(
                    |err| {
                        TokenizerError::new(
                            ErrorKind::Internal,
                            format!("invalid UTF-8 in decode batch output: {err}"),
                        )
                    },
                )?,
            );
        }
        return Ok(results);
    }
}

#[rustler::nif]
pub fn tokenizer_vocab_size(tokenizer: Tokenizer) -> usize {
    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.resource.ptr) };
    unsafe { ffi::iree_tokenizer_vocab_token_count(vocab) }
}

#[rustler::nif]
pub fn tokenizer_vocab_capacity(tokenizer: Tokenizer) -> usize {
    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.resource.ptr) };
    unsafe { ffi::iree_tokenizer_vocab_capacity(vocab) }
}

#[rustler::nif]
pub fn tokenizer_model_type(tokenizer: Tokenizer) -> String {
    tokenizer.resource.model_type.clone()
}

#[rustler::nif]
pub fn tokenizer_token_to_id(tokenizer: Tokenizer, token: rustler::Binary) -> Option<i32> {
    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.resource.ptr) };
    let id =
        unsafe { ffi::iree_tokenizer_vocab_lookup(vocab, ffi::make_string_view(token.as_slice())) };
    (id >= 0).then_some(id)
}

#[rustler::nif]
pub fn tokenizer_id_to_token(tokenizer: Tokenizer, id: i32) -> Option<String> {
    if id < 0 {
        return None;
    }

    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.resource.ptr) };
    let capacity = unsafe { ffi::iree_tokenizer_vocab_capacity(vocab) };
    if id as usize >= capacity {
        return None;
    }
    let view = unsafe { ffi::iree_tokenizer_vocab_token_text(vocab, id) };
    if view.data.is_null() || view.size == 0 {
        None
    } else {
        string_view_to_string(view).ok()
    }
}

#[rustler::nif]
pub fn tokenizer_bos_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.bos)
}

#[rustler::nif]
pub fn tokenizer_eos_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.eos)
}

#[rustler::nif]
pub fn tokenizer_unk_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.unk)
}

#[rustler::nif]
pub fn tokenizer_pad_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.pad)
}

#[rustler::nif]
pub fn tokenizer_sep_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.sep)
}

#[rustler::nif]
pub fn tokenizer_cls_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.cls)
}

#[rustler::nif]
pub fn tokenizer_mask_token_id(tokenizer: Tokenizer) -> Option<i32> {
    special_id(&tokenizer.resource, |ids| ids.mask)
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn encode_stream_new(
    tokenizer: Tokenizer,
    opts: Vec<EncodeOption>,
) -> Result<crate::stream::EncodeStream> {
    let options = parse_encode_options(opts);
    let state = EncodeStreamState::new(
        tokenizer.resource.clone(),
        options.add_special_tokens,
        options.max_chunk_bytes,
    )?;
    Ok(crate::stream::EncodeStream {
        resource: ResourceArc::new(EncodeStreamResource {
            _tokenizer: tokenizer.resource,
            inner: Mutex::new(Some(state)),
        }),
    })
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn decode_stream_new(
    tokenizer: Tokenizer,
    opts: Vec<DecodeOption>,
) -> Result<crate::stream::DecodeStream> {
    let options = parse_decode_options(opts);
    let state = DecodeStreamState::new(tokenizer.resource.clone(), options.skip_special_tokens)?;
    Ok(crate::stream::DecodeStream {
        resource: ResourceArc::new(DecodeStreamResource {
            _tokenizer: tokenizer.resource,
            inner: Mutex::new(Some(state)),
        }),
    })
}

pub fn encode_impl(
    tokenizer: &TokenizerResource,
    text: &[u8],
    add_special_tokens: bool,
    track_offsets: bool,
) -> Result<Encoding> {
    let mut capacity = text.len() / 2 + 16;
    // Native encode should never need more than O(input bytes) token slots. If
    // it keeps returning RESOURCE_EXHAUSTED past this bound, surface the native
    // pending-state bug instead of doubling buffers until the BEAM is killed.
    let max_capacity = text.len().saturating_mul(8).saturating_add(1024).max(64);
    // We always tell IREE to populate token offsets even when the caller
    // did not request them, because `encoding_metadata` needs them to map
    // UNK token positions back to their source text slice. The offsets are
    // only surfaced to Elixir when `track_offsets` is true.
    let flags = encode_flags(add_special_tokens, true);

    loop {
        let mut ids = vec![0i32; capacity];
        let mut type_ids = vec![0u8; capacity];
        let mut offsets = vec![ffi::iree_tokenizer_offset_t { start: 0, end: 0 }; capacity];
        let mut token_count = 0usize;

        let status = unsafe {
            ffi::iree_tokenizer_encode(
                tokenizer.ptr,
                ffi::make_string_view(text),
                flags,
                ffi::iree_tokenizer_token_output_t {
                    capacity,
                    token_ids: ids.as_mut_ptr(),
                    token_offsets: offsets.as_mut_ptr(),
                    type_ids: type_ids.as_mut_ptr(),
                },
                ffi::system_allocator(),
                &mut token_count,
            )
        };

        if is_resource_exhausted(status) {
            if capacity >= max_capacity {
                let native_error = check_status(status).err().unwrap_or_else(|| {
                    TokenizerError::new(
                        ErrorKind::ResourceExhausted,
                        "native encode exhausted output capacity",
                    )
                });
                return Err(TokenizerError::new(
                    native_error.kind,
                    format!(
                        "{}; bounded output capacity reached ({capacity} >= {max_capacity} token slots for {} input bytes)",
                        native_error.message,
                        text.len()
                    ),
                ));
            }
            unsafe { ffi::iree_status_ignore(status) };
            capacity = capacity
                .max(text.len() + 64)
                .saturating_mul(2)
                .min(max_capacity);
            continue;
        }

        check_status(status)?;

        // The underlying IREE tokenizer does not always return
        // RESOURCE_EXHAUSTED when the output buffer fills exactly: for
        // small-vocab / byte-fallback heavy inputs it stops at `capacity`
        // silently, leaving us with a prefix. Treat a full buffer as
        // suspected truncation and grow until we have headroom above the
        // worst-case upper bound of one token per input byte plus slack for
        // special tokens.
        if token_count == capacity && capacity <= text.len() + 16 {
            if capacity >= max_capacity {
                return Err(TokenizerError::new(
                    ErrorKind::ResourceExhausted,
                    format!(
                        "native encode filled output capacity beyond bounded limit ({capacity} >= {max_capacity} token slots for {} input bytes)",
                        text.len()
                    ),
                ));
            }
            capacity = capacity
                .max(text.len() + 64)
                .saturating_mul(2)
                .min(max_capacity);
            continue;
        }

        ids.truncate(token_count);
        type_ids.truncate(token_count);
        offsets.truncate(token_count);

        let (special_tokens_mask, tokens) = encoding_metadata(tokenizer, &ids, text, &offsets);

        let returned_offsets = if track_offsets {
            Some(
                offsets
                    .into_iter()
                    .map(|offset| (offset.start as u64, offset.end as u64))
                    .collect(),
            )
        } else {
            None
        };

        return Ok(Encoding {
            ids,
            type_ids,
            offsets: returned_offsets,
            attention_mask: vec![1; token_count],
            special_tokens_mask,
            tokens,
        });
    }
}

pub fn decode_impl(
    tokenizer: &TokenizerResource,
    ids: &[i32],
    skip_special_tokens: bool,
) -> Result<String> {
    let mut capacity = ids.len() * 4 + 64;
    let flags = decode_flags(skip_special_tokens);

    loop {
        let mut bytes = vec![0u8; capacity];
        let mut written = 0usize;
        let status = unsafe {
            ffi::iree_tokenizer_decode(
                tokenizer.ptr,
                ffi::iree_tokenizer_token_id_list_t {
                    count: ids.len(),
                    values: ids.as_ptr(),
                },
                flags,
                ffi::make_mutable_string_view(&mut bytes),
                ffi::system_allocator(),
                &mut written,
            )
        };

        if is_resource_exhausted(status) {
            unsafe { ffi::iree_status_ignore(status) };
            capacity = capacity.max(ids.len() * 8 + 128) * 2;
            continue;
        }

        check_status(status)?;
        bytes.truncate(written);
        return String::from_utf8(bytes).map_err(|err| {
            TokenizerError::new(
                ErrorKind::Internal,
                format!("invalid UTF-8 in decode output: {err}"),
            )
        });
    }
}

fn parse_encode_options(opts: Vec<EncodeOption>) -> ParsedEncodeOptions {
    let mut parsed = ParsedEncodeOptions {
        add_special_tokens: true,
        track_offsets: false,
        max_chunk_bytes: 65_536,
    };

    for opt in opts {
        match opt {
            EncodeOption::AddSpecialTokens(value) => parsed.add_special_tokens = value,
            EncodeOption::TrackOffsets(value) => parsed.track_offsets = value,
            EncodeOption::MaxChunkBytes(value) => parsed.max_chunk_bytes = value,
        }
    }

    parsed
}

fn parse_decode_options(opts: Vec<DecodeOption>) -> ParsedDecodeOptions {
    let mut parsed = ParsedDecodeOptions {
        skip_special_tokens: true,
    };

    for opt in opts {
        match opt {
            DecodeOption::SkipSpecialTokens(value) => parsed.skip_special_tokens = value,
        }
    }

    parsed
}

fn encode_flags(add_special_tokens: bool, track_offsets: bool) -> u32 {
    let mut flags = ffi::encode_flag_bits::NONE;
    if add_special_tokens {
        flags |= ffi::encode_flag_bits::ADD_SPECIAL_TOKENS;
    }
    if track_offsets {
        flags |= ffi::encode_flag_bits::TRACK_OFFSETS;
    }
    flags
}

fn decode_flags(skip_special_tokens: bool) -> u32 {
    if skip_special_tokens {
        ffi::decode_flag_bits::SKIP_SPECIAL_TOKENS
    } else {
        ffi::decode_flag_bits::NONE
    }
}

fn string_view_to_string(
    view: ffi::iree_string_view_t,
) -> std::result::Result<String, std::string::FromUtf8Error> {
    if view.data.is_null() || view.size == 0 {
        return Ok(String::new());
    }

    let bytes = unsafe { slice::from_raw_parts(view.data as *const u8, view.size) };
    String::from_utf8(bytes.to_vec())
}

fn special_id(
    tokenizer: &TokenizerResource,
    accessor: impl Fn(ffi::iree_tokenizer_special_ids_t) -> i32,
) -> Option<i32> {
    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.ptr) };
    let ids = unsafe { ffi::iree_tokenizer_vocab_special_ids(vocab) };
    let value = accessor(ids);
    (value >= 0).then_some(value)
}

struct ParsedEncodeOptions {
    add_special_tokens: bool,
    track_offsets: bool,
    max_chunk_bytes: usize,
}

struct ParsedDecodeOptions {
    skip_special_tokens: bool,
}

pub(crate) fn invalid_argument(message: impl Into<String>) -> TokenizerError {
    TokenizerError::new(ErrorKind::InvalidArgument, message)
}

// Metaspace marker (Unicode U+2581 LOWER ONE EIGHTH BLOCK) used by
// SentencePiece-style tokenizers (Unigram + SentencePiece BPE) to mark word
// starts inside vocab token texts. UTF-8 encoding is 3 bytes.
const METASPACE_MARKER: &[u8] = "\u{2581}".as_bytes();

fn encoding_metadata(
    tokenizer: &TokenizerResource,
    ids: &[i32],
    text: &[u8],
    offsets: &[ffi::iree_tokenizer_offset_t],
) -> (Vec<u8>, Vec<String>) {
    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.ptr) };
    let unk_id = unsafe { ffi::iree_tokenizer_vocab_special_ids(vocab) }.unk;

    // Pre-compute vocab token text for every id; we need it both for the
    // returned `tokens` field and for tracking metaspace overhead.
    let vocab_texts: Vec<String> = ids.iter().map(|&id| vocab_token_text(vocab, id)).collect();

    // The native IREE tokenizer (in this vendored bundle) writes per-token
    // offsets in the *transform buffer* — i.e. the post-normalizer string
    // with metaspace `▁` markers injected — not in the original input. To
    // match elixir-nx/tokenizers (which surfaces UNK substring text in the
    // `tokens` field for vocabularies without byte_fallback), we need to
    // map each UNK token's transform-buffer offset back to a slice of the
    // original input. We do that by walking the token sequence and
    // accumulating the byte difference between the transform buffer and
    // the original input that has been introduced by metaspace prefixes
    // up to (but not including) each token. Each metaspace prefix adds 3
    // bytes of `▁` to the transform; if the metaspace is at the start of
    // the input it consumes no source bytes (net +3), otherwise it
    // consumes one source space byte (net +2).
    let metaspace_offsets = compute_metaspace_overheads(&vocab_texts, offsets);

    let mut special_tokens_mask = Vec::with_capacity(ids.len());
    let mut tokens = Vec::with_capacity(ids.len());

    for (index, &id) in ids.iter().enumerate() {
        let attrs = unsafe { ffi::iree_tokenizer_vocab_token_attrs(vocab, id) };
        special_tokens_mask.push(u8::from(
            (attrs & ffi::IREE_TOKENIZER_TOKEN_ATTR_SPECIAL) != 0,
        ));

        // For the per-position `tokens` field: when the model has a UNK
        // token and the current id is UNK, return the source text slice
        // that produced it instead of the literal `<unk>` vocab string.
        // This makes encodings human-readable for vocabularies that do
        // not have byte-fallback coverage (e.g. T5 SentencePiece Unigram)
        // and matches elixir-nx/tokenizers byte-for-byte.
        let token = if unk_id >= 0 && id == unk_id {
            unk_source_slice(
                text,
                offsets.get(index),
                metaspace_offsets.get(index).copied(),
            )
            .unwrap_or_else(|| vocab_texts[index].clone())
        } else {
            vocab_texts[index].clone()
        };

        tokens.push(token);
    }

    (special_tokens_mask, tokens)
}

fn vocab_token_text(vocab: *const ffi::iree_tokenizer_vocab_t, id: i32) -> String {
    let view = unsafe { ffi::iree_tokenizer_vocab_token_text(vocab, id) };
    string_view_to_string(view).unwrap_or_default()
}

// For each token, returns the cumulative number of bytes the transform
// buffer has grown by relative to the original input *before* this token
// starts. Used to translate transform-buffer offsets back to original
// offsets. Only meaningful for SentencePiece-style metaspace tokenizers;
// for tokenizers that do not use the metaspace marker the result is all
// zeros, which leaves transform-buffer offsets unchanged.
fn compute_metaspace_overheads(
    vocab_texts: &[String],
    offsets: &[ffi::iree_tokenizer_offset_t],
) -> Vec<usize> {
    let mut result = Vec::with_capacity(vocab_texts.len());
    let mut overhead: usize = 0;
    let mut seen_metaspace = false;

    for (index, vocab_text) in vocab_texts.iter().enumerate() {
        result.push(overhead);

        if vocab_text.as_bytes().starts_with(METASPACE_MARKER) {
            // First metaspace token whose transform_start is at the very
            // beginning of the buffer corresponds to "start of input" (no
            // source space was consumed): the `▁` is purely additive, so
            // the buffer grew by 3 bytes. Every other metaspace replaces a
            // source space (1 byte) with a `▁` (3 bytes), so the buffer
            // grows by 2 bytes per occurrence.
            let at_input_start = !seen_metaspace
                && offsets
                    .get(index)
                    .map(|offset| offset.start == 0)
                    .unwrap_or(false);

            if at_input_start {
                overhead += METASPACE_MARKER.len();
            } else {
                overhead += METASPACE_MARKER.len() - 1;
            }
            seen_metaspace = true;
        }
    }

    result
}

fn unk_source_slice(
    text: &[u8],
    offset: Option<&ffi::iree_tokenizer_offset_t>,
    metaspace_overhead: Option<usize>,
) -> Option<String> {
    let offset = offset?;
    let overhead = metaspace_overhead?;

    if offset.end <= offset.start {
        return None;
    }

    let original_start = offset.start.checked_sub(overhead)?;
    let original_end = offset.end.checked_sub(overhead)?;
    if original_start >= original_end || original_end > text.len() {
        return None;
    }

    Some(String::from_utf8_lossy(&text[original_start..original_end]).into_owned())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct TokenizerMetadata {
    pub(crate) decode_strategy: DecodeStrategy,
    pub(crate) stream_encode_strategy: StreamEncodeStrategy,
}

impl Default for DecodeStrategy {
    fn default() -> Self {
        Self::Native
    }
}

impl Default for StreamEncodeStrategy {
    fn default() -> Self {
        Self::Native
    }
}

fn tokenizer_from_raw(
    raw: *mut ffi::iree_tokenizer_t,
    metadata: TokenizerMetadata,
) -> Result<Tokenizer> {
    let model_type = string_view_to_string(unsafe { ffi::iree_tokenizer_model_type_name(raw) })
        .map_err(|err| {
            TokenizerError::new(
                ErrorKind::Internal,
                format!("invalid UTF-8 in tokenizer metadata: {err}"),
            )
        })?;

    Ok(Tokenizer {
        resource: ResourceArc::new(TokenizerResource {
            ptr: raw,
            model_type,
            decode_strategy: metadata.decode_strategy,
            stream_encode_strategy: metadata.stream_encode_strategy,
        }),
    })
}

fn tiktoken_config_by_name(encoding: &str) -> Result<*const ffi::iree_tokenizer_tiktoken_config_t> {
    let config = unsafe {
        ffi::iree_tokenizer_tiktoken_config_by_name(ffi::make_string_view(encoding.as_bytes()))
    };

    if config.is_null() {
        Err(invalid_argument(format!(
            "unknown tiktoken encoding {encoding:?}; supported encodings: {}",
            SUPPORTED_TIKTOKEN_ENCODINGS.join(", ")
        )))
    } else {
        Ok(config)
    }
}

pub(crate) fn tokenizer_metadata_from_hf_json(json: &[u8]) -> TokenizerMetadata {
    let Ok(root) = serde_json::from_slice::<Value>(json) else {
        return TokenizerMetadata::default();
    };

    let decode_strategy = if is_sentencepiece_bpe_decoder(&root) {
        DecodeStrategy::SentencePieceBpe
    } else {
        DecodeStrategy::Native
    };

    let stream_encode_strategy = infer_stream_encode_strategy(&root);
    TokenizerMetadata {
        decode_strategy,
        stream_encode_strategy,
    }
}

fn infer_stream_encode_strategy(root: &Value) -> StreamEncodeStrategy {
    // Regex normalizers containing `$` need future input to distinguish a
    // line boundary from a chunk boundary. This is model-independent: every
    // downstream model would otherwise observe prematurely normalized text.
    if has_end_anchored_regex_normalizer(root) {
        return StreamEncodeStrategy::BufferedFinalize;
    }

    let model_type = root
        .get("model")
        .and_then(|model| model.get("type"))
        .and_then(Value::as_str);

    match model_type {
        Some("Unigram") => StreamEncodeStrategy::BufferedFinalize,
        Some("BPE")
            if is_exact_byte_level_bpe_candidate(root)
                || has_digits_byte_level_sequence(root)
                || root.get("pre_tokenizer").is_none()
                || root.get("pre_tokenizer") == Some(&Value::Null)
                || has_right_aligned_digit_split_pre_tokenizer(root)
                || is_sentencepiece_bpe_decoder(root)
                || is_metaspace_byte_fallback_bpe_decoder(root) =>
        {
            StreamEncodeStrategy::BufferedFinalize
        }
        _ => StreamEncodeStrategy::Native,
    }
}

// Digits can retain an arbitrarily long non-digit parent segment. Keep it
// intact until EOF rather than letting native stream ring boundaries split it.
fn has_digits_byte_level_sequence(root: &Value) -> bool {
    let Some(pre) = root.get("pre_tokenizer") else {
        return false;
    };
    pre.get("type").and_then(Value::as_str) == Some("Sequence")
        && pre
            .get("pretokenizers")
            .and_then(Value::as_array)
            .is_some_and(|children| {
                children.len() == 2
                    && children[0].get("type").and_then(Value::as_str) == Some("Digits")
                    && children[1].get("type").and_then(Value::as_str) == Some("ByteLevel")
            })
}

fn has_end_anchored_regex_normalizer(root: &Value) -> bool {
    fn node_matches(node: &Value) -> bool {
        let Some(object) = node.as_object() else {
            return false;
        };

        match object.get("type").and_then(Value::as_str) {
            Some("Sequence") => object
                .get("normalizers")
                .and_then(Value::as_array)
                .is_some_and(|children| children.iter().any(node_matches)),
            Some("Replace") => object
                .get("pattern")
                .and_then(Value::as_object)
                .and_then(|pattern| pattern.get("Regex"))
                .and_then(Value::as_str)
                .is_some_and(regex_contains_end_anchor),
            _ => false,
        }
    }

    root.get("normalizer").is_some_and(node_matches)
}

fn regex_contains_end_anchor(pattern: &str) -> bool {
    let mut escaped = false;
    let mut in_class = false;

    for byte in pattern.bytes() {
        if escaped {
            escaped = false;
            continue;
        }

        match byte {
            b'\\' => escaped = true,
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'$' if !in_class => return true,
            _ => {}
        }
    }

    false
}

fn is_exact_byte_level_bpe_candidate(root: &Value) -> bool {
    let Some(model) = root.get("model").and_then(Value::as_object) else {
        return false;
    };
    if model.get("type").and_then(Value::as_str) != Some("BPE")
        || model
            .get("byte_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || model
            .get("fuse_unk")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || model
            .get("end_of_word_suffix")
            .is_some_and(|value| !value.is_null())
    {
        return false;
    }

    if root.get("normalizer").is_some_and(|value| !value.is_null()) {
        return false;
    }

    let Some(pre_tokenizer) = root.get("pre_tokenizer").and_then(Value::as_object) else {
        return false;
    };
    pre_tokenizer.get("type").and_then(Value::as_str) == Some("ByteLevel")
        && pre_tokenizer
            .get("use_regex")
            .and_then(Value::as_bool)
            .unwrap_or(true)
        && !pre_tokenizer
            .get("add_prefix_space")
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

fn has_right_aligned_digit_split_pre_tokenizer(root: &Value) -> bool {
    const PATTERN: &str = r"\d{1,3}(?=(?:\d{3})*\b)";

    fn node_matches(node: &Value, pattern: &str) -> bool {
        let Some(obj) = node.as_object() else {
            return false;
        };

        match obj.get("type").and_then(Value::as_str) {
            Some("Sequence") => obj
                .get("pretokenizers")
                .and_then(Value::as_array)
                .is_some_and(|children| children.iter().any(|child| node_matches(child, pattern))),
            Some("Split") => {
                obj.get("pattern")
                    .and_then(Value::as_object)
                    .and_then(|pattern_obj| pattern_obj.get("Regex"))
                    .and_then(Value::as_str)
                    == Some(pattern)
                    && obj.get("behavior").and_then(Value::as_str) == Some("Isolated")
                    && obj.get("invert").and_then(Value::as_bool) == Some(false)
            }
            _ => false,
        }
    }

    root.get("pre_tokenizer")
        .is_some_and(|node| node_matches(node, PATTERN))
}

fn is_sentencepiece_bpe_decoder(root: &Value) -> bool {
    let model_type = root
        .get("model")
        .and_then(|model| model.get("type"))
        .and_then(Value::as_str);

    if model_type != Some("BPE") {
        return false;
    }

    let Some(decoder) = root.get("decoder") else {
        return false;
    };

    let Some(decoders) = decoder
        .as_object()
        .filter(|object| object.get("type").and_then(Value::as_str) == Some("Sequence"))
        .and_then(|object| object.get("decoders"))
        .and_then(Value::as_array)
    else {
        return false;
    };

    let has_replace = decoders.iter().any(is_sentencepiece_replace_decoder);
    let has_fuse = decoders
        .iter()
        .any(|decoder| decoder_type(decoder) == Some("Fuse"));
    let has_strip = decoders.iter().any(is_sentencepiece_strip_decoder);

    has_replace && has_fuse && has_strip
}

fn is_metaspace_byte_fallback_bpe_decoder(root: &Value) -> bool {
    let model_type = root
        .get("model")
        .and_then(|model| model.get("type"))
        .and_then(Value::as_str);

    if model_type != Some("BPE") {
        return false;
    }

    let Some(decoder) = root.get("decoder") else {
        return false;
    };

    let Some(decoders) = decoder
        .as_object()
        .filter(|object| object.get("type").and_then(Value::as_str) == Some("Sequence"))
        .and_then(|object| object.get("decoders"))
        .and_then(Value::as_array)
    else {
        return false;
    };

    let has_replace = decoders.iter().any(is_sentencepiece_replace_decoder);
    let has_byte_fallback = decoders
        .iter()
        .any(|decoder| decoder_type(decoder) == Some("ByteFallback"));
    let has_fuse = decoders
        .iter()
        .any(|decoder| decoder_type(decoder) == Some("Fuse"));

    has_replace && has_byte_fallback && has_fuse
}

fn decoder_type(value: &Value) -> Option<&str> {
    value.as_object()?.get("type")?.as_str()
}

fn is_sentencepiece_replace_decoder(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };

    if object.get("type").and_then(Value::as_str) != Some("Replace") {
        return false;
    }

    object
        .get("pattern")
        .and_then(Value::as_object)
        .and_then(|pattern| pattern.get("String"))
        .and_then(Value::as_str)
        == Some("▁")
        && object.get("content").and_then(Value::as_str) == Some(" ")
}

fn is_sentencepiece_strip_decoder(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };

    object.get("type").and_then(Value::as_str) == Some("Strip")
        && object.get("content").and_then(Value::as_str) == Some(" ")
        && object.get("start").and_then(Value::as_i64) == Some(1)
        && object.get("stop").and_then(Value::as_i64) == Some(0)
}

pub(crate) fn decode_sentencepiece_bpe(
    tokenizer: &TokenizerResource,
    ids: &[i32],
    skip_special_tokens: bool,
) -> Result<String> {
    let vocab = unsafe { ffi::iree_tokenizer_vocab(tokenizer.ptr) };
    let mut output = String::new();
    let mut pending_bytes = Vec::new();

    for &id in ids {
        if id < 0 {
            continue;
        }

        let attrs = unsafe { ffi::iree_tokenizer_vocab_token_attrs(vocab, id) };
        let is_special = (attrs & ffi::IREE_TOKENIZER_TOKEN_ATTR_SPECIAL) != 0;
        if skip_special_tokens && is_special {
            continue;
        }

        let token =
            string_view_to_string(unsafe { ffi::iree_tokenizer_vocab_token_text(vocab, id) })
                .map_err(|err| {
                    TokenizerError::new(
                        ErrorKind::Internal,
                        format!("invalid UTF-8 in tokenizer metadata: {err}"),
                    )
                })?;

        if let Some(byte) = parse_byte_fallback_token(&token) {
            pending_bytes.push(byte);
            continue;
        }

        flush_pending_bytes(&mut output, &mut pending_bytes);
        output.push_str(&token.replace('▁', " "));
    }

    flush_pending_bytes(&mut output, &mut pending_bytes);

    if output.starts_with(' ') {
        output.remove(0);
    }

    Ok(output)
}

fn parse_byte_fallback_token(token: &str) -> Option<u8> {
    if token.len() != 6 || !token.starts_with("<0x") || !token.ends_with('>') {
        return None;
    }

    u8::from_str_radix(&token[3..5], 16).ok()
}

fn flush_pending_bytes(output: &mut String, pending_bytes: &mut Vec<u8>) {
    if pending_bytes.is_empty() {
        return;
    }

    output.push_str(&String::from_utf8_lossy(pending_bytes));
    pending_bytes.clear();
}

// ---------------------------------------------------------------------------
// Pre-tokenizer regex sanitization.
//
// The vendored IREE regex parser only accepts `(?!X)` when `X` is a single
// atom (literal, char class, shorthand, dot, Unicode property). HF tokenizers
// in the wild use richer lookahead bodies — e.g. Laguna-XS.2 ships
// `(?:\r?\n)+(?!\r?\n)`, where the lookahead body is `\r?\n` (atom + `?`
// quantifier + atom). The C parser rejects that with
// "unbalanced parentheses in lookahead" and the whole tokenizer fails to load.
//
// We can't patch the vendored C parser, so we pre-process the JSON here and
// drop negative lookaheads whose presence is provably redundant given the
// preceding greedy quantifier. Specifically, `(?:BODY)+(?!BODY)` and
// `(?:BODY)*(?!BODY)` collapse to `(?:BODY)+` / `(?:BODY)*` because a greedy
// quantifier already consumes maximally and a further match starting with
// BODY is impossible at the next position. Lookaheads we can't prove
// redundant are left in place so the C parser raises its original error.
// ---------------------------------------------------------------------------

fn sanitize_huggingface_json(json: &[u8]) -> Option<Vec<u8>> {
    let mut root: Value = serde_json::from_slice(json).ok()?;
    let mut modified = false;
    if let Some(node) = root.get_mut("pre_tokenizer") {
        modified |= sanitize_pre_tokenizer_node(node);
    }
    if modified {
        serde_json::to_vec(&root).ok()
    } else {
        None
    }
}

// ERNIE and Raon express "group digit runs into threes from the right" with
// positive lookahead plus `\G`/`\A`/`\z`, which the vendored regex engine
// does not support. Replace that part of the Sequence with the existing
// optimized `thousands` Split pattern (`\d{1,3}(?=(?:\d{3})*\b)`).
fn rewrite_sequence_digit_grouping(obj: &mut serde_json::Map<String, Value>) -> bool {
    let Some(list) = obj.get_mut("pretokenizers").and_then(Value::as_array_mut) else {
        return false;
    };
    let split_regex = |child: &Value| -> Option<String> {
        let object = child.as_object()?;
        if object.get("type").and_then(Value::as_str) != Some("Split") {
            return None;
        }
        object
            .get("pattern")?
            .get("Regex")?
            .as_str()
            .map(str::to_owned)
    };
    let thousands_split = || {
        serde_json::json!({
            "type": "Split",
            "pattern": {"Regex": "\\d{1,3}(?=(?:\\d{3})*\\b)"},
            "behavior": "Isolated",
            "invert": false
        })
    };

    let is_ernie_digit_split = |regex: &str| -> bool {
        (regex.contains("\\p{Nd}") || regex.contains("[\\p{Nd}]"))
            && (regex.contains("(?=") || regex.contains("\\G") || regex.contains("\\A"))
    };
    let ernie_indices: Vec<usize> = list
        .iter()
        .enumerate()
        .filter(|(_, child)| {
            split_regex(child)
                .map(|regex| is_ernie_digit_split(&regex))
                .unwrap_or(false)
        })
        .map(|(index, _)| index)
        .collect();
    let digits_index = list.iter().position(|child| {
        child
            .as_object()
            .and_then(|o| o.get("type"))
            .and_then(Value::as_str)
            == Some("Digits")
    });
    if ernie_indices.len() == 3 {
        let insert_at = digits_index.map(|i| i + 1).unwrap_or(ernie_indices[0]);
        let mut rebuilt = Vec::with_capacity(list.len());
        for (index, child) in list.drain(..).enumerate() {
            if index == insert_at {
                rebuilt.push(thousands_split());
            }
            if ernie_indices.contains(&index) {
                continue;
            }
            rebuilt.push(child);
        }
        if digits_index.is_none() {
            // No existing Digits stage: isolate runs before grouping.
            rebuilt.insert(0, thousands_split());
        }
        *list = rebuilt;
        return true;
    }

    // Raon keeps its digit grouping inside the main Split:
    //   \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    // The positive lookahead + nested negative lookahead are unsupported by
    // the vendored engine. Strip that branch and turn on digits-from-right
    // regrouping inside the main Split (only digit-only segments are grouped),
    // so whitespace and punctuation boundaries are unchanged.
    const RAON_BRANCH: &str = "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))";
    for index in 0..list.len() {
        let Some(regex) = split_regex(&list[index]) else {
            continue;
        };
        let Some(position) = regex.find(RAON_BRANCH) else {
            continue;
        };
        let start = if position > 0 && regex.as_bytes()[position - 1] == b'|' {
            position - 1
        } else {
            position
        };
        let end = position + RAON_BRANCH.len();
        let mut stripped = regex;
        stripped.replace_range(start..end, "");
        let Some(pattern) = list[index]
            .as_object_mut()
            .and_then(|o| o.get_mut("pattern"))
            .and_then(Value::as_object_mut)
        else {
            continue;
        };
        pattern.insert("Regex".to_owned(), Value::String(stripped));
        // Regroup digit-only segments inside the Split itself so whitespace
        // and punctuation boundaries are unchanged.
        if let Some(object) = list[index].as_object_mut() {
            object.insert("iree_group_digits".to_owned(), Value::Bool(true));
            object.insert("iree_prefer_lookahead".to_owned(), Value::Bool(true));
        }
        return true;
    }

    false
}

// Rewrites `(?![CLASS])\p{L}` (Raon, mid-pattern) into the equivalent
// negated character class. The C parser only accepts negative lookaheads at
// the end of a branch, but here the lookahead guards a single letter atom, so
// `(?!CJK)\p{L}` is exactly `[^CJK \p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}]`.
fn rewrite_midpattern_letter_lookahead(pattern: &str) -> Option<String> {
    fn find_class_end(bytes: &[u8], mut i: usize) -> Option<usize> {
        let mut escaped = false;
        while i < bytes.len() {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b']' {
                return Some(i);
            }
            i += 1;
        }
        None
    }
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len());
    let mut i = 0;
    let mut changed = false;
    while i < bytes.len() {
        if pattern[i..].starts_with("(?!") && bytes.get(i + 3) == Some(&b'[') {
            let class_start = i + 3;
            if let Some(class_end) = find_class_end(bytes, class_start + 1) {
                let close = class_end + 1;
                let after = close + 1;
                if bytes.get(close) == Some(&b')') && pattern[after..].starts_with("\\p{L}") {
                    out.push_str("[^");
                    out.push_str(&pattern[class_start + 1..class_end]);
                    out.push_str("\\p{M}\\p{N}\\p{P}\\p{S}\\p{Z}\\p{C}]");
                    i = after + 5;
                    changed = true;
                    continue;
                }
            }
        }
        let ch_len = pattern[i..].chars().next().unwrap().len_utf8();
        out.push_str(&pattern[i..i + ch_len]);
        i += ch_len;
    }
    if changed && out != pattern {
        Some(out)
    } else {
        None
    }
}

// Tokenizers whose whitespace Split relies on the lookahead branch winning
// over the longer `\s+` fallback. The vendored executor otherwise prefers the
// longer fallback (needed for GPT2-style vocabularies with literal whitespace
// tokens such as hksgz), so this is opt-in per exact pattern.
const SPARK_SPLIT_WITH_LOOKAHEAD: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+";
const MAXWELL_SPLIT_WITH_LOOKAHEAD: &str = "[^\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

fn requires_prefer_lookahead(pattern: &str) -> bool {
    pattern == SPARK_SPLIT_WITH_LOOKAHEAD || pattern == MAXWELL_SPLIT_WITH_LOOKAHEAD
}

fn sanitize_pre_tokenizer_node(node: &mut Value) -> bool {
    let Some(obj) = node.as_object_mut() else {
        return false;
    };
    let kind = obj.get("type").and_then(Value::as_str).map(str::to_owned);
    match kind.as_deref() {
        Some("Sequence") => {
            let mut modified = rewrite_sequence_digit_grouping(obj);
            let child_matches = |target: &str| {
                obj.get("pretokenizers")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter().any(|child| {
                            child
                                .as_object()
                                .and_then(|o| o.get("pattern"))
                                .and_then(|p| p.get("Regex"))
                                .and_then(Value::as_str)
                                == Some(target)
                        })
                    })
                    .unwrap_or(false)
            };
            let has_spark = child_matches(SPARK_SPLIT_WITH_LOOKAHEAD);
            let has_maxwell = child_matches(MAXWELL_SPLIT_WITH_LOOKAHEAD);
            let has_raon = !has_spark
                && !has_maxwell
                && obj
                    .get("pretokenizers")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter().any(|child| {
                            child
                                .as_object()
                                .and_then(|o| o.get("iree_group_digits"))
                                .and_then(Value::as_bool)
                                == Some(true)
                        })
                    })
                    .unwrap_or(false);
            if has_spark || has_maxwell || has_raon {
                obj.insert("iree_ordered_parent_probe".to_owned(), Value::Bool(true));
                modified = true;
            }
            let Some(list) = obj.get_mut("pretokenizers").and_then(Value::as_array_mut) else {
                return modified;
            };
            if has_spark {
                if let Some(digits_index) = list.iter().position(|child| {
                    child
                        .as_object()
                        .and_then(|o| o.get("type"))
                        .and_then(Value::as_str)
                        == Some("Digits")
                }) {
                    if digits_index > 1 {
                        let digits = list.remove(digits_index);
                        list.insert(1, digits);
                        modified = true;
                    }
                }
            }
            for child in list.iter_mut() {
                modified |= sanitize_pre_tokenizer_node(child);
            }
            modified
        }
        Some("Split") => {
            let behavior_removed = obj.get("behavior").and_then(Value::as_str) == Some("Removed");
            let invert = obj.get("invert").and_then(Value::as_bool) == Some(true);
            let prefer_lookahead = obj
                .get("pattern")
                .and_then(Value::as_object)
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
                .is_some_and(requires_prefer_lookahead);
            if prefer_lookahead {
                obj.insert("iree_prefer_lookahead".to_owned(), Value::Bool(true));
            }
            let Some(pattern) = obj.get_mut("pattern").and_then(Value::as_object_mut) else {
                return prefer_lookahead;
            };
            let Some(current) = pattern
                .get("Regex")
                .and_then(Value::as_str)
                .map(str::to_owned)
            else {
                return prefer_lookahead;
            };
            let Some(rewritten) = rewrite_split_regex(&current) else {
                return prefer_lookahead;
            };
            if rewritten == current {
                return prefer_lookahead;
            }
            pattern.insert("Regex".to_owned(), Value::String(rewritten));
            // Aion/GigaChat use `Removed` + `invert` so the regex marks the
            // pieces to keep and everything else is discarded. Once the
            // redundant `\s+` fallback is dropped, an isolated space before a
            // digit is no longer part of any match; switch to `Isolated`
            // (keep unmatched text as its own segment) to preserve it.
            if behavior_removed && invert && current == AION_GPT_SPLIT_WITH_WHITESPACE_FALLBACK {
                obj.insert("behavior".to_owned(), Value::String("Isolated".to_owned()));
                obj.insert("invert".to_owned(), Value::Bool(false));
            }
            true
        }
        _ => false,
    }
}

fn rewrite_split_regex(pattern: &str) -> Option<String> {
    let mut current = pattern.to_owned();
    let mut changed = false;

    if let Some(rewritten) = rewrite_unicode_properties(&current) {
        current = rewritten;
        changed = true;
    }
    if let Some(rewritten) = rewrite_gpt_whitespace_fallback(&current) {
        current = rewritten;
        changed = true;
    }
    // The vendored class lexer treats each `\uXXXX` in a class as a single
    // codepoint and resets range state, so `[\u0E00-\u0E7F]` matches the
    // literal '-' too. Replace `\uXXXX` escapes with the actual character so
    // the lexer sees ordinary literal ranges (which it handles correctly).
    if let Some(rewritten) = rewrite_unicode_escapes(&current) {
        current = rewritten;
        changed = true;
    }

    if let Some(rewritten) = rewrite_midpattern_letter_lookahead(&current) {
        current = rewritten;
        changed = true;
    }
    if let Some(rewritten) = rewrite_unsupported_lookahead(&current) {
        current = rewritten;
        changed = true;
    }

    if changed {
        Some(current)
    } else {
        None
    }
}

// Rewrites `\uXXXX` (exactly four hex digits) to the literal UTF-8 character.
// The vendored class lexer resets range state after a `\u` escape, so
// `[\u0E00-\u0E7F]` otherwise matches a literal `-`.
fn rewrite_unicode_escapes(pattern: &str) -> Option<String> {
    fn is_regex_meta(c: char) -> bool {
        matches!(
            c,
            '.' | '*'
                | '+'
                | '?'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '|'
                | '^'
                | '$'
                | '\\'
                | '-'
        )
    }
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len());
    let mut i = 0;
    let mut in_class = false;
    let mut changed = false;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            // Only `\uXXXX` inside character classes suffers from the class
            // lexer resetting range state; outside classes the escape is fine
            // and a literal (e.g. U+200D in a group) can change matching.
            if in_class
                && i + 6 <= bytes.len()
                && bytes[i + 1] == b'u'
                && bytes[i + 2..i + 6].iter().all(|b| b.is_ascii_hexdigit())
            {
                let hex = std::str::from_utf8(&bytes[i + 2..i + 6]).unwrap();
                if let Ok(codepoint) = u32::from_str_radix(hex, 16) {
                    if let Some(ch) = char::from_u32(codepoint) {
                        if is_regex_meta(ch) {
                            out.push('\\');
                        }
                        out.push(ch);
                        i += 6;
                        changed = true;
                        continue;
                    }
                }
            }
            let ch_len = pattern[i..].chars().next().unwrap().len_utf8();
            out.push_str(&pattern[i..i + ch_len]);
            i += ch_len;
            if i < bytes.len() {
                let next_len = pattern[i..].chars().next().unwrap().len_utf8();
                out.push_str(&pattern[i..i + next_len]);
                i += next_len;
            }
            continue;
        }
        if bytes[i] == b'[' {
            in_class = true;
        } else if bytes[i] == b']' {
            in_class = false;
        }
        let ch_len = pattern[i..].chars().next().unwrap().len_utf8();
        out.push_str(&pattern[i..i + ch_len]);
        i += ch_len;
    }
    if changed && out != pattern {
        Some(out)
    } else {
        None
    }
}

// The vendored lexer only accepts general Unicode categories (L, N, P, M, S,
// Z, C) outside character classes. HuggingFace tokenizers also use
// subcategories (`\p{Nd}`) and script names (`\p{Han}`), so rewrite those to
// forms the lexer accepts:
//   * a subcategory outside a class becomes a one-element class, where the
//     lexer maps it to its general category (`Nd` -> N);
//   * `\p{Han}` becomes an explicit CJK ranges class (BMP ranges; the parity
//     corpus uses common Han characters).
// `\p{Nd}` maps to the general Number category (a superset: `²`, `½`, `Ⅷ`
// also match) and `\p{Han}` covers the common Han ranges including Ext B.
// Both are documented approximations; other subcategories/scripts are left to
// fail loudly rather than silently widen.
fn rewrite_unicode_properties(pattern: &str) -> Option<String> {
    const HAN_RANGES: &str = "㐀-䶿一-鿿豈-﫿々〇𠀀-𪛟";
    // An explicit scanner is needed because property names sit behind escapes
    // and character-class context changes how they are decoded.
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.char_indices().peekable();
    let mut in_class = false;
    let mut changed = false;
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '\\' => {
                if let Some(&(_, next)) = chars.peek() {
                    if next == 'p' || next == 'P' {
                        let negated = next == 'P';
                        chars.next(); // consume p/P
                        if let Some(&(_, '{')) = chars.peek() {
                            chars.next(); // consume {
                            let mut name = String::new();
                            let mut closed = false;
                            while let Some(&(_, c)) = chars.peek() {
                                chars.next();
                                if c == '}' {
                                    closed = true;
                                    break;
                                }
                                name.push(c);
                            }
                            if closed && (name == "Nd" || name == "Han") {
                                let body = if name == "Han" {
                                    HAN_RANGES.to_owned()
                                } else {
                                    format!("\\p{{{name}}}")
                                };
                                if in_class {
                                    if negated {
                                        // Negated script classes inside a class
                                        // are not needed by the current corpus.
                                        out.push('\\');
                                        out.push('P');
                                        out.push('{');
                                        out.push_str(&name);
                                        out.push('}');
                                    } else {
                                        out.push_str(&body);
                                    }
                                } else if negated {
                                    out.push_str("[^");
                                    out.push_str(&body);
                                    out.push(']');
                                } else {
                                    out.push('[');
                                    out.push_str(&body);
                                    out.push(']');
                                }
                                changed = true;
                                continue;
                            }
                            // Unknown/long property: copy verbatim so the C
                            // lexer reports the original error.
                            out.push('\\');
                            out.push(if negated { 'P' } else { 'p' });
                            out.push('{');
                            out.push_str(&name);
                            if closed {
                                out.push('}');
                            }
                            continue;
                        }
                        // `\p` / `\P` not followed by a property name.
                        out.push('\\');
                        out.push(if negated { 'P' } else { 'p' });
                        continue;
                    }
                    out.push('\\');
                    out.push(next);
                    chars.next();
                } else {
                    out.push('\\');
                }
            }
            '[' => {
                in_class = true;
                out.push('[');
            }
            ']' => {
                in_class = false;
                out.push(']');
            }
            _ => out.push(ch),
        }
        let _ = idx;
    }
    if changed && out != pattern {
        Some(out)
    } else {
        None
    }
}

const QWEN_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const SUPERWHISPER_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const KOLIBRI_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MINICPM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GLM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const PHONELLM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const LING_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

// Flint adds optional contractions to the two Unicode case branches.
const FLINT_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// Aion and GigaChat combine optional contractions with groups of up to three
// digits and allow a slash after a punctuation run.
const AION_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Horizon accepts ZWNJ/ZWJ in the letter branch and groups up to three digits.
const HORIZON_GPT_SPLIT_WITH_WHITESPACE_FALLBACK: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

fn rewrite_gpt_whitespace_fallback(pattern: &str) -> Option<String> {
    const TRAILING_WHITESPACE_FALLBACK: &str = r"|\s+";

    if pattern == QWEN_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == SUPERWHISPER_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == KOLIBRI_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == MINICPM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == GLM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == PHONELLM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == LING_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == FLINT_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == AION_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        || pattern == HORIZON_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
    {
        pattern
            .strip_suffix(TRAILING_WHITESPACE_FALLBACK)
            .map(str::to_owned)
    } else {
        None
    }
}

// Rewrites negative lookaheads whose bodies the C parser would reject *and*
// whose presence is provably redundant.
//
// Returns `Some(new)` if anything changed, `None` otherwise.
fn rewrite_unsupported_lookahead(pattern: &str) -> Option<String> {
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len());
    let mut i = 0;
    let mut modified = false;

    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            // Always emit escape pairs as a unit so `\(` etc. never confuse
            // the group scanner.
            out.push_str(&pattern[i..i + 2]);
            i += 2;
            continue;
        }

        if bytes[i] == b'[' {
            // Character class — copy verbatim, paren chars inside are literal.
            let end = find_char_class_end(bytes, i);
            let stop = end.unwrap_or(bytes.len() - 1);
            out.push_str(&pattern[i..=stop]);
            i = stop + 1;
            continue;
        }

        if i + 2 < bytes.len() && bytes[i] == b'(' && bytes[i + 1] == b'?' && bytes[i + 2] == b'!' {
            if let Some(close) = find_paren_close(bytes, i + 3) {
                let body = &pattern[i + 3..close];
                if !is_simple_lookahead_body(body) && prefix_makes_lookahead_redundant(&out, body) {
                    i = close + 1;
                    modified = true;
                    continue;
                }
            }
        }

        // Default: emit a single byte. Pattern is UTF-8; multibyte chars
        // start with a non-ASCII byte that isn't any of the regex meta chars
        // we branch on, so copying byte-by-byte preserves UTF-8 sequences.
        out.push(bytes[i] as char);
        i += 1;
    }

    if modified {
        Some(out)
    } else {
        None
    }
}

fn find_paren_close(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut depth: i32 = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'[' => {
                i = find_char_class_end(bytes, i)? + 1;
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                if depth == 0 {
                    return Some(i);
                }
                depth -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn find_char_class_end(bytes: &[u8], open: usize) -> Option<usize> {
    debug_assert_eq!(bytes[open], b'[');
    let mut i = open + 1;
    // POSIX: a literal `]` is permitted in the first position (also after `^`).
    if i < bytes.len() && bytes[i] == b'^' {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b']' {
        i += 1;
    }
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b']' => return Some(i),
            _ => i += 1,
        }
    }
    None
}

// Returns true if `body` is a single regex atom the C parser accepts inside
// `(?!...)` — i.e. there's no rewrite needed because the original regex
// already compiles.
fn is_simple_lookahead_body(body: &str) -> bool {
    let b = body.as_bytes();
    if b.is_empty() {
        return false;
    }
    if b[0] == b'\\' {
        if b.len() == 2 {
            return true; // \r \n \s \S \d \D \w \W ...
        }
        if b.len() >= 4 && (b[1] == b'p' || b[1] == b'P') && b[2] == b'{' && b[b.len() - 1] == b'}'
        {
            let inner = &body[3..body.len() - 1];
            return !inner.contains('{') && !inner.contains('}');
        }
        return false;
    }
    if b[0] == b'[' {
        return find_char_class_end(b, 0) == Some(b.len() - 1);
    }
    if body == "." {
        return true;
    }
    if body.chars().count() == 1 {
        let c = body.chars().next().unwrap();
        return !matches!(
            c,
            '(' | ')' | '|' | '*' | '+' | '?' | '[' | ']' | '{' | '}' | '\\' | '^' | '$' | '.'
        );
    }
    false
}

// True if `prefix` ends with `(?:BODY)+`, `(?:BODY)*`, or `(?:BODY){n,…}` so
// that a subsequent `(?!BODY)` is guaranteed to succeed and can be dropped.
fn prefix_makes_lookahead_redundant(prefix: &str, body: &str) -> bool {
    let plus = format!("(?:{})+", body);
    let star = format!("(?:{})*", body);
    prefix.ends_with(&plus) || prefix.ends_with(&star)
}

#[cfg(test)]
mod sanitize_tests {
    #[test]
    fn preserves_non_property_escapes_while_rewriting_properties() {
        assert_eq!(
            rewrite_split_regex(r"\s+|\p{Nd}+").as_deref(),
            Some(r"\s+|[\p{Nd}]+")
        );
        assert_eq!(
            rewrite_split_regex(r"[^\r\n\p{L}]?\p{Han}+").as_deref(),
            Some(r"[^\r\n\p{L}]?[㐀-䶿一-鿿豈-﫿々〇𠀀-𪛟]+")
        );
        // Outside a class, `\u` escapes are left alone.
        assert_eq!(rewrite_split_regex(r"a\u002Eb"), None);
        // Inside a class, a metacharacter stays escaped when expanded.
        assert_eq!(rewrite_split_regex(r"[\u002E]").as_deref(), Some(r"[\.]"));
        // An escaped backslash is not a Unicode escape.
        assert_eq!(rewrite_split_regex(r"\\u0041"), None);
    }

    #[test]
    fn rewrites_issue_whitespace_patterns() {
        for pattern in [
            AION_GPT_SPLIT_WITH_WHITESPACE_FALLBACK,
            HORIZON_GPT_SPLIT_WITH_WHITESPACE_FALLBACK,
        ] {
            let out = rewrite_split_regex(pattern).expect("expected rewrite");
            assert!(
                out.ends_with(r"\s+(?!\S)"),
                "whitespace fallback not removed: {out}"
            );
        }
    }

    #[test]
    fn aion_split_switches_to_isolated_after_rewrite() {
        let json = format!(
            r#"{{"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Removed","invert":true}}]}}}}"#,
            serde_json::to_string(AION_GPT_SPLIT_WITH_WHITESPACE_FALLBACK).unwrap()
        );
        let out = sanitize_huggingface_json(json.as_bytes()).expect("expected sanitized JSON");
        let root: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let split = &root["pre_tokenizer"]["pretokenizers"][0];
        assert_eq!(split["behavior"], "Isolated");
        assert_eq!(split["invert"], false);
    }

    #[test]
    fn prefer_lookahead_is_opt_in_per_issue_pattern() {
        assert!(requires_prefer_lookahead(SPARK_SPLIT_WITH_LOOKAHEAD));
        assert!(requires_prefer_lookahead(MAXWELL_SPLIT_WITH_LOOKAHEAD));
        assert!(!requires_prefer_lookahead(
            AION_GPT_SPLIT_WITH_WHITESPACE_FALLBACK
        ));
        assert!(!requires_prefer_lookahead(r"\s+(?!\S)|\s+"));
    }

    #[test]
    fn rewrites_midpattern_letter_lookahead() {
        let pattern = r"(?:(?:(?![\u4e00-\u9fa5\u3040-\u309f])\p{L})\p{M}*)+";
        let out = rewrite_midpattern_letter_lookahead(pattern).expect("expected rewrite");
        assert!(!out.contains("(?!"), "lookahead not removed: {out}");
        assert!(out.contains("[^"), "expected negated class, got {out}");
    }

    #[test]
    fn raon_sequence_rewrite_strips_digit_lookahead_and_sets_flags() {
        let raon_pattern = r" ?[\u4e00-\u9fa5]+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\s+(?!\S)|\s+";
        let json = format!(
            r#"{{"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","use_regex":false}}]}}}}"#,
            serde_json::to_string(raon_pattern).unwrap()
        );
        let out = sanitize_huggingface_json(json.as_bytes()).expect("expected sanitized JSON");
        let root: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let split = &root["pre_tokenizer"]["pretokenizers"][0];
        let regex = split["pattern"]["Regex"].as_str().unwrap();
        assert!(
            !regex.contains("(?!\\p{N})"),
            "digit lookahead kept: {regex}"
        );
        assert_eq!(split["iree_group_digits"], true);
        assert_eq!(split["iree_prefer_lookahead"], true);
    }

    #[test]
    fn rewrites_subcategory_and_script_properties_outside_classes() {
        assert_eq!(
            rewrite_split_regex("\\p{Nd}{1,3}").as_deref(),
            Some("[\\p{Nd}]{1,3}")
        );
        assert_eq!(
            rewrite_split_regex("\\P{Nd}").as_deref(),
            Some("[^\\p{Nd}]")
        );
        let han = rewrite_split_regex("[^\\p{L}\\p{N}]?[\\p{Han}]+").expect("expected rewrite");
        assert!(
            han.contains("[㐀-䶿"),
            "Han ranges must be literal, got {han}"
        );
        assert!(han.contains("一-鿿"));
        // Other subcategories are left alone: the C lexer would widen them to
        // the general category, which is silently wrong.
        assert!(rewrite_split_regex("\\p{Lu}").is_none());
        assert!(rewrite_split_regex("\\p").is_none());
        assert!(rewrite_split_regex("\\p{N").is_none());
    }

    #[test]
    fn rewrites_flint_whitespace_fallback() {
        let pattern = super::FLINT_GPT_SPLIT_WITH_WHITESPACE_FALLBACK;
        assert_eq!(
            super::rewrite_split_regex(pattern),
            Some(pattern.strip_suffix(r"|\s+").unwrap().to_owned())
        );
        assert!(
            super::rewrite_split_regex(&pattern.replace("(?i:'s|'t|'re|'ve|'m|'ll|'d)?", ""))
                .is_none()
        );
    }

    use super::*;

    #[test]
    fn drops_redundant_lookahead_after_greedy_group() {
        // Laguna-XS.2 first Split pattern.
        let input = r"(?:\r?\n)+(?!\r?\n)";
        let out = rewrite_unsupported_lookahead(input).expect("expected rewrite");
        assert_eq!(out, r"(?:\r?\n)+");
    }

    #[test]
    fn drops_redundant_lookahead_after_star_group() {
        let input = r"(?:ab|cd)*(?!ab|cd)";
        let out = rewrite_unsupported_lookahead(input).expect("expected rewrite");
        assert_eq!(out, r"(?:ab|cd)*");
    }

    #[test]
    fn leaves_simple_atom_lookahead_alone() {
        // (?!\S) is what the C parser already accepts.
        let input = r"\s+(?!\S)|\s+";
        assert!(rewrite_unsupported_lookahead(input).is_none());
    }

    #[test]
    fn drops_qwen_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out =
            rewrite_split_regex(QWEN_GPT_SPLIT_WITH_WHITESPACE_FALLBACK).expect("expected rewrite");
        assert_eq!(
            out,
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"
        );
    }

    #[test]
    fn drops_superwhisper_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out = rewrite_split_regex(SUPERWHISPER_GPT_SPLIT_WITH_WHITESPACE_FALLBACK)
            .expect("expected rewrite");
        assert_eq!(
            out,
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"
        );
    }

    #[test]
    fn drops_kolibri_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out = rewrite_split_regex(KOLIBRI_GPT_SPLIT_WITH_WHITESPACE_FALLBACK)
            .expect("expected rewrite");
        assert_eq!(
            out,
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"
        );
    }

    #[test]
    fn drops_minicpm_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out = rewrite_split_regex(MINICPM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK)
            .expect("expected rewrite");
        assert_eq!(
            out,
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"
        );
    }

    #[test]
    fn drops_glm_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out =
            rewrite_split_regex(GLM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK).expect("expected rewrite");
        assert_eq!(
            out,
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"
        );
    }

    #[test]
    fn drops_ling_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out =
            rewrite_split_regex(LING_GPT_SPLIT_WITH_WHITESPACE_FALLBACK).expect("expected rewrite");
        assert_eq!(
            out,
            r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)"
        );
    }

    #[test]
    fn drops_phonellm_gpt_whitespace_fallback_for_bytelevel_split_parity() {
        let out = rewrite_split_regex(PHONELLM_GPT_SPLIT_WITH_WHITESPACE_FALLBACK)
            .expect("expected rewrite");
        assert_eq!(
            out,
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)"
        );
    }

    #[test]
    fn leaves_deepseek_gpt_whitespace_fallback_for_native_boundary_handling() {
        let input = concat!(
            r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
            "\r\n",
            r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
            "\r\n",
            r##"]*|\s*["##,
            "\r\n",
            r##"]+|\s+(?!\S)|\s+"##,
        );
        assert!(rewrite_split_regex(input).is_none());
    }

    #[test]
    fn leaves_motif_whitespace_fallback_unchanged() {
        let input = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert!(rewrite_split_regex(input).is_none());
    }

    #[test]
    fn leaves_unsupported_lookahead_alone_when_not_redundant() {
        // No preceding greedy quantifier matching the body — we can't prove
        // redundancy and must surface the original error.
        let input = r"foo(?!bar)";
        assert!(rewrite_unsupported_lookahead(input).is_none());
    }

    #[test]
    fn handles_full_laguna_second_pattern_unchanged() {
        // The lookahead bodies here (`\S`) are simple atoms — no rewrite.
        let input = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert!(rewrite_unsupported_lookahead(input).is_none());
    }

    #[test]
    fn ignores_paren_chars_inside_character_class() {
        // `(?!` inside a char class is literal `(`, `?`, `!`.
        let input = r"[(?!]+";
        assert!(rewrite_unsupported_lookahead(input).is_none());
    }

    #[test]
    fn ignores_escaped_parens() {
        let input = r"\(\?\!foo\)";
        assert!(rewrite_unsupported_lookahead(input).is_none());
    }

    #[test]
    fn sanitize_huggingface_json_rewrites_split_inside_sequence() {
        let json = br#"{
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split",
                     "pattern": {"Regex": "(?:\\r?\\n)+(?!\\r?\\n)"},
                     "behavior": "MergedWithNext",
                     "invert": false},
                    {"type": "ByteLevel"}
                ]
            }
        }"#;
        let rewritten = sanitize_huggingface_json(json).expect("expected sanitized JSON output");
        let value: Value = serde_json::from_slice(&rewritten).unwrap();
        let pattern = value
            .get("pre_tokenizer")
            .and_then(|v| v.get("pretokenizers"))
            .and_then(|v| v.get(0))
            .and_then(|v| v.get("pattern"))
            .and_then(|v| v.get("Regex"))
            .and_then(|v| v.as_str())
            .expect("Regex field");
        assert_eq!(pattern, r"(?:\r?\n)+");
    }

    #[test]
    fn sanitize_huggingface_json_no_change_returns_none() {
        let json = br#"{"pre_tokenizer": {"type": "ByteLevel"}}"#;
        assert!(sanitize_huggingface_json(json).is_none());
    }

    #[test]
    fn buffers_streams_only_for_exact_byte_level_candidate() {
        let exact = serde_json::json!({
            "model": {"type": "BPE", "byte_fallback": false, "fuse_unk": false, "ignore_merges": false},
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": true, "add_prefix_space": false}
        });
        assert!(is_exact_byte_level_bpe_candidate(&exact));
        assert_eq!(
            infer_stream_encode_strategy(&exact),
            StreamEncodeStrategy::BufferedFinalize
        );

        for unsafe_root in [
            serde_json::json!({
                "model": {"type": "BPE", "ignore_merges": true},
                "pre_tokenizer": {"type": "ByteLevel", "use_regex": true}
            }),
            serde_json::json!({
                "model": {"type": "BPE"},
                "pre_tokenizer": {"type": "ByteLevel", "use_regex": false}
            }),
            serde_json::json!({
                "model": {"type": "BPE"},
                "normalizer": {"type": "Lowercase"},
                "pre_tokenizer": {"type": "ByteLevel", "use_regex": true}
            }),
        ] {
            assert!(!is_exact_byte_level_bpe_candidate(&unsafe_root));
            assert_eq!(
                infer_stream_encode_strategy(&unsafe_root),
                StreamEncodeStrategy::Native
            );
        }
    }

    #[test]
    fn keeps_non_byte_level_bpe_streaming_native() {
        let root = serde_json::json!({
            "model": {"type": "BPE"},
            "pre_tokenizer": {"type": "Whitespace"}
        });
        assert_eq!(
            infer_stream_encode_strategy(&root),
            StreamEncodeStrategy::Native
        );
    }

    #[test]
    fn buffers_bpe_with_end_anchored_regex_normalizer() {
        for model_type in ["BPE", "WordPiece", "WordLevel"] {
            let root = serde_json::json!({
                "model": {"type": model_type},
                "normalizer": {
                    "type": "Sequence",
                    "normalizers": [
                        {"type": "Replace", "pattern": {"Regex": "\\n$"}, "content": ""},
                        {"type": "NFC"}
                    ]
                },
                "pre_tokenizer": {"type": "ByteLevel", "use_regex": false}
            });

            assert!(has_end_anchored_regex_normalizer(&root));
            assert_eq!(
                infer_stream_encode_strategy(&root),
                StreamEncodeStrategy::BufferedFinalize
            );

            for pattern in [r"\$", r"[$]", r"price\$", r"[^$]"] {
                let negative = serde_json::json!({
                    "model": {"type": model_type},
                    "normalizer": {
                        "type": "Replace",
                        "pattern": {"Regex": pattern},
                        "content": ""
                    },
                    "pre_tokenizer": {"type": "Whitespace"}
                });
                assert!(!has_end_anchored_regex_normalizer(&negative));
                assert_eq!(
                    infer_stream_encode_strategy(&negative),
                    StreamEncodeStrategy::Native
                );
            }
        }
    }
}
