// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Whitespace segmenter for pre-tokenization.
//
// Matches HuggingFace's two whitespace pre-tokenizers:
//
// - `WhitespaceSplit` (`split_word_runs=false`): splits on Unicode whitespace
//   boundaries. Each non-whitespace run becomes a segment.
//   Example: "hello world" -> segments ["hello", "world"]
//
// - `Whitespace` (`split_word_runs=true`): splits with the regex
//   `\w+|[^\w\s]+`. Runs of Unicode word characters and runs of non-word,
//   non-whitespace characters become separate segments; whitespace is
//   discarded.
//   Example: "hello.world!" -> ["hello", ".", "world", "!"]
//
// Streaming Behavior:
// - Scans input codepoint-by-codepoint
// - Emits segments as soon as a boundary is found
// - Buffers segment start position for partial processing
// - finalize() emits final segment if input didn't end on a boundary

#ifndef IREE_TOKENIZER_SEGMENTER_WHITESPACE_H_
#define IREE_TOKENIZER_SEGMENTER_WHITESPACE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Allocates a whitespace segmenter that splits on whitespace boundaries.
// Non-whitespace runs become segments; whitespace is consumed between them.
// When |split_word_runs| is true, word-character runs and non-word-character
// runs are also split from each other (HuggingFace `Whitespace` semantics);
// otherwise every non-whitespace run is kept whole (`WhitespaceSplit`).
iree_status_t iree_tokenizer_segmenter_whitespace_allocate(
    bool split_word_runs, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_SEGMENTER_WHITESPACE_H_
