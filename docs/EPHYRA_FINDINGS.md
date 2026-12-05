# Ephyra findings

Property-based parity audit of `IREE.Tokenizers` against
`elixir-nx/tokenizers`, driven by [ephyra 0.0.1](https://crates.io/crates/ephyra).

Run it with:

```bash
MIX_ENV=test mix compile
cd bench/ephyra && cargo test            # green properties
cd bench/ephyra && cargo test -- --ignored   # open gaps (expected to fail)
```

The Rust suite spawns `bench/ephyra/driver.exs`, which encodes the same inputs
with both tokenizers on the checked-in `test/fixtures/*.json` files. ephyra
shrinks failures to minimal counterexamples and prints a replay point.

## Finding 1 — `Whitespace` pre-tokenizer semantics (fixed)

**Symptom** (fixture `minimal_wordpiece`):

```text
"hello."
  iree  ids=[0]      tokens=["hello."]          offsets=[{0, 6}]
  ref   ids=[1, 0]   tokens=["hello", "[UNK]"]  offsets=[{0, 5}, {5, 6}]
```

HuggingFace has two whitespace pre-tokenizers:

* `Whitespace`: `Regex::new(r"\w+|[^\w\s]+")` — runs of word characters and
  runs of non-word/non-space characters.
* `WhitespaceSplit`: split on `char::is_whitespace`.

The vendored runtime mapped both to an ASCII-whitespace segmenter, so
punctuation stayed attached to the word and Unicode spaces (U+2003, U+00A0,
U+3000) were not boundaries. ephyra's generator included `.`, `!`, `'`, `_`,
digits and `\u{2003}` and found the divergence immediately; shrinking produced
`"hello."`.

**Fix.** `iree/tokenizer/segmenter/whitespace.c` classifies codepoints and
splits runs (`\w` vs `[^\w\s]`) for `Whitespace`, while `WhitespaceSplit` keeps
whole non-whitespace runs. `segmenter_json.c` selects the mode per JSON type.
`\w` uses the vendored Unicode category tables; `\s` uses
`iree_unicode_is_whitespace`.

UNK `tokens` now follow the reference per model family: WordPiece and BPE
report the literal unknown-token string (`[UNK]`, `<unk>`), while Unigram
reports the surface piece that produced the id. `encoding_metadata` applies the
source-slice substitution only for Unigram.

Two related fixes came out of the review:

* `Sequence[Whitespace, Metaspace]` keeps the `▁` marker attached to the word
  for pure-word input (IREE runs the Metaspace normalizer before the segmenter,
  so `▁` is treated as a word character). Punctuation inside that sequence and
  transform-space offsets remain open (see findings 2/4).
* `WhitespaceSplit` remains whitespace-only and uses the Unicode White_Space
  property.

**Regression.** `test/iree_tokenizers/ephyra_regression_test.exs`.

## Finding 2 — `\w` category approximation (open)

The vendored Unicode tables expose coarse categories, not Rust regex's exact
`\w` (`Alphabetic | M | Nd | Pc | Join_Control`). Other-number characters such
as `²`, `½`, `①` are treated as word characters, and Other_Alphabetic symbols
such as `Ⓐ` are treated as non-word, so `Whitespace` splits `x²` / `Ⓐb`
differently from the reference. Fixing this needs a real Alphabetic/Nd table.

## Finding 3 — added-token offsets and mask (open)

`bpe_bytelevel_minimal`, text `<|endoftext|>`:

```text
iree: offsets=[{0,0}] special=[1]
ref : offsets=[{0,13}] special=[0]
```

The pre-normalization special-token matcher emits the token id and type id but
never writes `token_offsets`, leaving the caller's zero-initialized offsets.
`special_tokens_mask` is derived from the vocab `SPECIAL` attribute, while
HuggingFace marks only tokens inserted by the post-processor.

Reproduce: `cargo test -- --ignored bpe_special_token_metadata`.

## Finding 4 — Metaspace offsets stay in transform-buffer space (open)

`unigram_sequence_normalizer_utf8`, `"a\u{2003}b"`:

```text
iree: offsets=[{0,3},{3,7}]
ref : offsets=[{0,1},{0,4}]
```

Every offset is shifted by the 3-byte `▁` injected by the synthesized
normalizer. `encode_impl` receives only ids/offsets from the C runtime, not the
post-normalization text, so it cannot invert the mapping.

Reproduce: `cargo test -- --ignored metaspace_offsets`.

## Finding 5 — long Unigram unknown run (open)

A 126-byte run of unknown text is emitted as two UNKs: IREE ends with
`["...hel<endoft", "e"]`, the reference with `["...hel<endofte"]`. Appears only
above a length threshold; the incremental/partial-segment finalization splits
the final bytes.

Reproduce: `cargo test -- --ignored unigram_long_input`.

## Finding 6 — BPE over-merge with a leading Unicode space (open)

`bpe_bytelevel_minimal`, `"\u{2003}lolohelhellohello<\|endoftext\|>"`:

```text
iree: [..., "hello"]
ref : [..., "he", "llo"]
```

Repeated inputs (`"hello" * 4`, `"helhelhellohello"`) now match on `main`, but
a leading U+2003 changes the partial-segment window and the tail over-merges
again. This is the same BPE window/partial-segment family as the KLM long-CJK
bug; that specific case is fixed by PR #109 (not this PR), which routes
`Sequence[Split, ByteLevel(use_regex=false)]` segments through the exact heap.

Reproduce: `cargo test -- --ignored bpe_ids_match_reference`.

## Notes

* ephyra is pinned with `ephyra = "=0.0.1"`; its API is not frozen.
* The deadlock, repeated-input and Metaspace-whitespace bugs found by this
  audit on the older `v0.8.2` base are already fixed on `main`; their
  properties now pass.
