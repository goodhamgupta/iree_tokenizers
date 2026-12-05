// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/whitespace.h"

#include <string.h>

#include "iree/base/internal/unicode.h"

//===----------------------------------------------------------------------===//
// Whitespace Segmenter Implementation
//===----------------------------------------------------------------------===//

// Whitespace segmenter: no additional config beyond base.
typedef struct iree_tokenizer_segmenter_whitespace_t {
  iree_tokenizer_segmenter_t base;
  iree_allocator_t allocator;
  // When true, split into runs of Unicode word characters (`\w+`) and runs of
  // non-word, non-whitespace characters (`[^\w\s]+`), matching HuggingFace's
  // `Whitespace` pre-tokenizer. When false, every non-whitespace run is a
  // segment, matching `WhitespaceSplit`.
  bool split_word_runs;
} iree_tokenizer_segmenter_whitespace_t;

// Segment classes used to detect run boundaries.
enum {
  IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE = 0,
  IREE_TOKENIZER_WHITESPACE_CLASS_WORD = 1,
  IREE_TOKENIZER_WHITESPACE_CLASS_NON_WORD = 2,
};

// Whitespace state: tracks if we're inside a segment.
typedef struct iree_tokenizer_segmenter_whitespace_state_t {
  iree_tokenizer_segmenter_state_t base;
  // True if we've started a segment but haven't found its end yet.
  bool in_segment;
  // Start position of current segment (cumulative offset across all calls).
  // When in_segment is true, this marks where the segment began.
  iree_host_size_t segment_start;
  // Segment class of the in-progress segment (word or non-word run).
  uint8_t segment_class;
  // Total bytes processed across all process() calls.
  // Used to compute cumulative segment positions and final segment end.
  iree_host_size_t bytes_processed;

  // Finalize state: tracks pending segment and scan position for incremental
  // finalize with limited output capacity.
  // True if we have a segment to emit.
  bool finalize_has_pending;
  iree_host_size_t finalize_pending_start;  // Start of pending segment.
  iree_host_size_t finalize_pending_end;    // End of pending segment.
  iree_host_size_t finalize_scan_position;  // Where to resume scanning.
} iree_tokenizer_segmenter_whitespace_state_t;

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_whitespace_vtable;

iree_status_t iree_tokenizer_segmenter_whitespace_allocate(
    bool split_word_runs, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  iree_tokenizer_segmenter_whitespace_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(*segmenter), (void**)&segmenter));

  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_whitespace_vtable,
      sizeof(iree_tokenizer_segmenter_whitespace_state_t));
  segmenter->allocator = allocator;
  segmenter->split_word_runs = split_word_runs;

  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_whitespace_destroy(
    iree_tokenizer_segmenter_t* segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_whitespace_t* self =
      (iree_tokenizer_segmenter_whitespace_t*)segmenter;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_segmenter_whitespace_state_initialize(
    const iree_tokenizer_segmenter_t* segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_whitespace_state_t* state =
      (iree_tokenizer_segmenter_whitespace_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.segmenter = segmenter;
  state->in_segment = false;
  state->segment_start = 0;
  state->segment_class = IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE;
  state->bytes_processed = 0;
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_whitespace_state_deinitialize(
    iree_tokenizer_segmenter_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

// Returns true for Unicode connector punctuation (`\p{Pc}`), which is part of
// the regex `\w` class.
static inline bool iree_tokenizer_is_connector_punctuation(uint32_t cp) {
  return cp == 0x005F || cp == 0x203F || cp == 0x2040 || cp == 0x2054 ||
         cp == 0xFE33 || cp == 0xFE34 || (cp >= 0xFE4D && cp <= 0xFE4F) ||
         cp == 0xFF3F;
}

// Classifies a codepoint the way HuggingFace's `Whitespace` pre-tokenizer does
// with the regex `\w+|[^\w\s]+`:
//   - `\w` is `[\\p{Alphabetic}\\p{M}\\p{Nd}\\p{Pc}\\p{Join_Control}]`.
//   - `\s` is the Unicode White_Space property.
//
// U+2581 (the SentencePiece/Metaspace replacement character) is treated as a
// word character: in a `Sequence[Whitespace, Metaspace]` the normalizer runs
// before the segmenter, so without this the marker would split from the word
// it prefixes (`▁hello` would become `▁`, `hello`).
//
// The vendored category tables only expose coarse Number and Punctuation
// groups, so other-number codepoints (`²`, `½`, `①`) stay word characters here
// even though the regex would split them, and Other_Alphabetic symbols such as
// `Ⓐ` are split instead of kept. This is a documented approximation; see
// docs/EPHYRA_FINDINGS.md finding 2.
static inline uint8_t iree_tokenizer_segmenter_whitespace_classify(
    const iree_tokenizer_segmenter_whitespace_t* segmenter, uint32_t cp) {
  if (iree_unicode_is_whitespace(cp)) {
    return IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE;
  }
  if (!segmenter->split_word_runs) {
    return IREE_TOKENIZER_WHITESPACE_CLASS_WORD;
  }
  if (iree_tokenizer_is_connector_punctuation(cp) || cp == 0x200C ||
      cp == 0x200D || cp == 0x2581 || iree_unicode_is_letter(cp) ||
      iree_unicode_is_mark(cp) || iree_unicode_is_number(cp)) {
    return IREE_TOKENIZER_WHITESPACE_CLASS_WORD;
  }
  return IREE_TOKENIZER_WHITESPACE_CLASS_NON_WORD;
}

static iree_status_t iree_tokenizer_segmenter_whitespace_state_process(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  const iree_tokenizer_segmenter_whitespace_t* segmenter =
      (const iree_tokenizer_segmenter_whitespace_t*)state->segmenter;

  *out_consumed = 0;
  *out_segment_count = 0;

  if (input.size == 0) {
    return iree_ok_status();
  }

  // Never decode (and therefore never classify) an incomplete trailing
  // codepoint: leave it for the next call. The tokenizer pipeline normally
  // truncates the segmenter view to complete codepoints, but be defensive.
  iree_host_size_t complete_size =
      input.size -
      iree_unicode_utf8_incomplete_tail_length(input.data, input.size);

  iree_host_size_t segment_count = 0;
  iree_host_size_t position = 0;

  while (position < complete_size) {
    iree_host_size_t codepoint_start = position;
    uint32_t codepoint = iree_unicode_utf8_decode(input, &position);
    uint8_t cls =
        iree_tokenizer_segmenter_whitespace_classify(segmenter, codepoint);

    if (cls == IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE) {
      if (self->in_segment) {
        // Whitespace ends the current segment.
        if (segment_count >= output.capacity) {
          // No room for this segment. Reconsume from the segment start so the
          // whole segment is retried on the next call.
          iree_host_size_t relative_start =
              self->segment_start - self->bytes_processed;
          self->in_segment = false;
          *out_consumed = relative_start;
          self->bytes_processed += relative_start;
          *out_segment_count = segment_count;
          return iree_ok_status();
        }
        output.values[segment_count].start =
            self->segment_start - self->bytes_processed;
        output.values[segment_count].end = codepoint_start;
        segment_count++;
        self->in_segment = false;
      }
      continue;
    }

    if (!self->in_segment) {
      self->in_segment = true;
      self->segment_start = self->bytes_processed + codepoint_start;
      self->segment_class = cls;
      continue;
    }

    if (cls != self->segment_class) {
      // A word/non-word run boundary ends the current segment. Emit it (or
      // reconsume the whole segment if the output is full).
      if (segment_count >= output.capacity) {
        iree_host_size_t relative_start =
            self->segment_start - self->bytes_processed;
        self->in_segment = false;
        *out_consumed = relative_start;
        self->bytes_processed += relative_start;
        *out_segment_count = segment_count;
        return iree_ok_status();
      }
      output.values[segment_count].start =
          self->segment_start - self->bytes_processed;
      output.values[segment_count].end = codepoint_start;
      segment_count++;

      self->segment_start = self->bytes_processed + codepoint_start;
      self->segment_class = cls;
    }
  }

  // Pull-based: if we're mid-segment at end of input, don't consume those
  // bytes. Leave them for finalize() which will receive them as
  // remaining_input.
  if (self->in_segment) {
    // segment_start is absolute; convert to relative for this input chunk.
    iree_host_size_t relative_start =
        self->segment_start - self->bytes_processed;
    self->bytes_processed += relative_start;
    *out_consumed = relative_start;
  } else {
    self->bytes_processed += position;
    *out_consumed = position;
  }
  *out_segment_count = segment_count;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_whitespace_state_finalize(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t remaining_input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  const iree_tokenizer_segmenter_whitespace_t* segmenter =
      (const iree_tokenizer_segmenter_whitespace_t*)state->segmenter;

  iree_host_size_t segment_count = 0;

  // If we have a pending segment from a previous capacity-limited call,
  // emit it first.
  if (self->finalize_has_pending) {
    if (output.capacity == 0) {
      *out_segment_count = 0;
      return iree_ok_status();
    }
    output.values[segment_count].start = self->finalize_pending_start;
    output.values[segment_count].end = self->finalize_pending_end;
    ++segment_count;
    self->finalize_has_pending = false;

    // If that filled output, we're done for this call.
    if (segment_count >= output.capacity) {
      *out_segment_count = segment_count;
      return iree_ok_status();
    }
  }

  // Resume scanning from saved position (0 on first call).
  iree_host_size_t position = self->finalize_scan_position;
  iree_host_size_t complete_size =
      remaining_input.size -
      iree_unicode_utf8_incomplete_tail_length(remaining_input.data,
                                               remaining_input.size);

  iree_host_size_t segment_start = position;
  uint8_t segment_class = IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE;

  while (position < complete_size) {
    iree_host_size_t codepoint_start = position;
    uint32_t codepoint = iree_unicode_utf8_decode(remaining_input, &position);
    uint8_t cls =
        iree_tokenizer_segmenter_whitespace_classify(segmenter, codepoint);

    if (cls == IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE) {
      if (segment_class != IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE) {
        // Emit the run that just ended (if capacity allows).
        if (segment_count >= output.capacity) {
          self->finalize_has_pending = true;
          self->finalize_pending_start = segment_start;
          self->finalize_pending_end = codepoint_start;
          self->finalize_scan_position = codepoint_start;
          self->in_segment = true;  // Signal has_pending.
          *out_segment_count = segment_count;
          return iree_ok_status();
        }
        output.values[segment_count].start = segment_start;
        output.values[segment_count].end = codepoint_start;
        ++segment_count;
        segment_class = IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE;
      }
      continue;
    }

    if (segment_class == IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE) {
      segment_start = codepoint_start;
      segment_class = cls;
    } else if (cls != segment_class) {
      if (segment_count >= output.capacity) {
        self->finalize_has_pending = true;
        self->finalize_pending_start = segment_start;
        self->finalize_pending_end = codepoint_start;
        self->finalize_scan_position = codepoint_start;
        self->in_segment = true;  // Signal has_pending.
        *out_segment_count = segment_count;
        return iree_ok_status();
      }
      output.values[segment_count].start = segment_start;
      output.values[segment_count].end = codepoint_start;
      ++segment_count;
      segment_start = codepoint_start;
      segment_class = cls;
    }
  }

  // Emit the final run if there is one. Include any incomplete trailing bytes
  // in it: at end of stream they belong to the final segment.
  if (segment_class != IREE_TOKENIZER_WHITESPACE_CLASS_WHITESPACE) {
    iree_host_size_t end = remaining_input.size;
    if (segment_count >= output.capacity) {
      self->finalize_has_pending = true;
      self->finalize_pending_start = segment_start;
      self->finalize_pending_end = end;
      self->finalize_scan_position = end;
      self->in_segment = true;  // Signal has_pending.
      *out_segment_count = segment_count;
      return iree_ok_status();
    }
    output.values[segment_count].start = segment_start;
    output.values[segment_count].end = end;
    ++segment_count;
  }

  // All done - clear finalize state.
  self->finalize_scan_position = 0;
  self->in_segment = false;
  *out_segment_count = segment_count;
  return iree_ok_status();
}

static bool iree_tokenizer_segmenter_whitespace_state_has_pending(
    const iree_tokenizer_segmenter_state_t* state) {
  const iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  // Has pending if we're in the middle of a segment.
  return self->in_segment;
}

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_whitespace_vtable = {
        .destroy = iree_tokenizer_segmenter_whitespace_destroy,
        .state_initialize =
            iree_tokenizer_segmenter_whitespace_state_initialize,
        .state_deinitialize =
            iree_tokenizer_segmenter_whitespace_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_whitespace_state_process,
        .state_finalize = iree_tokenizer_segmenter_whitespace_state_finalize,
        .state_has_pending =
            iree_tokenizer_segmenter_whitespace_state_has_pending,
};
