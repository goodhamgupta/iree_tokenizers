//! Property tests that compare `IREE.Tokenizers` against `elixir-nx/tokenizers`
//! on the checked-in JSON fixtures.
//!
//! Run with:
//!
//! ```bash
//! MIX_ENV=test mix compile
//! cd bench/ephyra && cargo test
//! ```
//!
//! Tests marked `#[ignore]` document open parity gaps. Each carries the ephyra
//! replay point that produced its minimized counterexample; see
//! `docs/EPHYRA_FINDINGS.md`.

use ephyra::prelude::*;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Driver {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Driver {
    fn start() -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = dir.parent().unwrap().parent().unwrap();
        let build = std::env::var_os("IREE_EPHYRA_MIX_BUILD_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("_build/test"));
        let mut command = Command::new("elixir");
        for app in ["iree_tokenizers", "tokenizers", "jason"] {
            let ebin = build.join("lib").join(app).join("ebin");
            assert!(
                ebin.is_dir(),
                "missing {}; compile with MIX_ENV=test first",
                ebin.display()
            );
            command.arg("-pa").arg(ebin);
        }
        let mut child = command
            .arg(dir.join("driver.exs"))
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("start the Elixir driver");
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            input,
            output,
        }
    }

    fn compare(&mut self, request: Value) -> Value {
        writeln!(self.input, "{request}").expect("send a case to Elixir");
        let mut line = String::new();
        let length = self
            .output
            .read_line(&mut line)
            .expect("read the Elixir response");
        assert!(length > 0, "Elixir driver exited on {request}");
        serde_json::from_str(&line).expect("parse the Elixir response")
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

thread_local! {
    static DRIVER: RefCell<Option<Driver>> = const { RefCell::new(None) };
}

fn compare(request: Value) -> Value {
    DRIVER.with(|driver| {
        driver
            .borrow_mut()
            .get_or_insert_with(Driver::start)
            .compare(request)
    })
}

fn encode(fixture: &str, text: &str, special: bool) -> Value {
    compare(json!({
        "property": "encode", "fixture": fixture,
        "text": text, "special": special,
    }))
}

/// Asserts that both tokenizers agree, and reports an IREE-side error with a
/// readable message instead of a bare JSON diff.
fn assert_encode_parity(fixture: &str, text: &str, response: &Value) {
    assert!(
        response["actual"].get("error").is_none(),
        "{fixture} returned an error for {text:?}: {}",
        response["actual"]["error"]
    );
    assert_eq!(
        response["actual"], response["expected"],
        "{fixture} diverged for {text:?}"
    );
}

fn assert_no_error(fixture: &str, text: &str, response: &Value) {
    assert!(
        response["actual"].get("error").is_none(),
        "{fixture} returned an error for {text:?}: {}",
        response["actual"]["error"]
    );
}

fn words() -> impl Gen<Value = (Vec<&'static str>, bool)> {
    let parts = gens::pick_from(vec![
        "hello", "world", "token", "s", "more", "text", "z", "é", "🚀", "\u{0301}", "[UNK]", " ",
        "\t", "\n", "\u{2003}", ".", "!", "..", "?!", "_", "1", "'", "-",
    ]);
    (gens::vec(parts).len(0..=24), gens::bool())
}

#[ephyra::test(gen = words())]
fn wordpiece_matches_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let text = parts.concat();
    let response = encode("minimal_wordpiece", &text, special);
    assert_encode_parity("minimal_wordpiece", &text, &response);
}

#[ephyra::test(gen = words())]
fn json_defaults_match_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let text = parts.concat();
    let response = encode("minimal_wordpiece_padded", &text, special);
    assert_encode_parity("minimal_wordpiece_padded", &text, &response);
}

#[ephyra::test(gen = words())]
fn left_truncation_matches_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let text = parts.concat();
    let response = encode("minimal_wordpiece_left_truncation", &text, special);
    assert_encode_parity("minimal_wordpiece_left_truncation", &text, &response);
}

fn bpe_fragments() -> impl Gen<Value = (Vec<(&'static str, bool)>, bool)> {
    let parts = gens::pick_from(vec![
        "hello",
        "world",
        "hel",
        "lo",
        "wor",
        "ld",
        " ",
        "  ",
        "!",
        "",
        "<|endoftext|>",
        "<|end",
        "oftext|>",
        "\u{2003}",
        "🚀",
    ]);
    (gens::vec((parts, gens::bool())).len(0..=32), gens::bool())
}

/// Guards the fixed "encode deadlock" bug: long or special-token-heavy inputs
/// used to surface `INTERNAL; encode deadlock ...` from the C runtime instead
/// of growing the token buffer. See docs/EPHYRA_FINDINGS.md.
#[ephyra::test(gen = bpe_fragments())]
fn bpe_encode_never_errors(input: (Vec<(&str, bool)>, bool)) {
    let (fragments, special) = input;
    let text: String = fragments.iter().map(|(part, _)| *part).collect();
    let response = encode("bpe_bytelevel_minimal", &text, special);
    assert_no_error("bpe_bytelevel_minimal", &text, &response);
}

#[ephyra::test(gen = bpe_fragments())]
#[ignore = "open parity gap: BPE over-merge with leading Unicode space (docs/EPHYRA_FINDINGS.md finding 6)"]
fn bpe_ids_match_reference(input: (Vec<(&str, bool)>, bool)) {
    let (fragments, special) = input;
    let text: String = fragments.iter().map(|(part, _)| *part).collect();
    let response = encode("bpe_bytelevel_minimal", &text, special);
    assert_no_error("bpe_bytelevel_minimal", &text, &response);
    assert_eq!(
        response["actual"]["ids"], response["expected"]["ids"],
        "bpe_bytelevel_minimal ids diverged for {text:?}"
    );
}

#[ephyra::test(gen = bpe_fragments())]
fn encode_stream_matches_one_shot(input: (Vec<(&str, bool)>, bool)) {
    let (fragments, special) = input;
    let mut chunks = vec![String::new()];
    for (part, split_after) in fragments {
        chunks.last_mut().unwrap().push_str(part);
        if split_after {
            chunks.push(String::new());
        }
    }
    let response = compare(json!({
        "property": "encode_stream", "fixture": "bpe_bytelevel_minimal",
        "chunks": chunks, "special": special,
    }));
    assert_eq!(response["actual"], response["expected"]);
}

#[ephyra::test(gen = words())]
fn unigram_sequence_normalizer_ids_match_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let text = parts.concat();
    let response = encode("unigram_sequence_normalizer_utf8", &text, special);
    assert_no_error("unigram_sequence_normalizer_utf8", &text, &response);
    assert_eq!(
        response["actual"]["ids"], response["expected"]["ids"],
        "unigram_sequence_normalizer_utf8 ids diverged for {text:?}"
    );
}

/// OPEN: a long unknown run is split into a second UNK for the final bytes.
/// Minimized counterexample ends with `...hel<endoft` + `e` instead of one
/// UNK token. See docs/EPHYRA_FINDINGS.md (finding 4).
#[ephyra::test(gen = bpe_fragments())]
#[ignore = "open parity gap: long-input Unigram tail splits the final bytes (docs/EPHYRA_FINDINGS.md finding 5)"]
fn unigram_long_input_ids_match_reference(input: (Vec<(&str, bool)>, bool)) {
    let (fragments, special) = input;
    let text: String = fragments.iter().map(|(part, _)| *part).collect();
    let response = encode("unigram_sequence_normalizer_utf8", &text, special);
    assert_no_error("unigram_sequence_normalizer_utf8", &text, &response);
    assert_eq!(
        response["actual"]["ids"], response["expected"]["ids"],
        "unigram_sequence_normalizer_utf8 ids diverged for {text:?}"
    );
}

fn utf8_splits() -> impl Gen<Value = (Vec<(bool, bool)>, bool)> {
    (
        gens::vec((gens::bool(), gens::bool())).len(0..=32),
        gens::bool(),
    )
}

#[ephyra::test(gen = utf8_splits())]
fn decode_stream_matches_one_shot(input: (Vec<(bool, bool)>, bool)) {
    let (splits, special) = input;
    let mut chunks = vec![vec![]];
    for (split_inside, split_after) in splits {
        // The fixture encodes 🚀 as two tokens, each holding half of its UTF-8 bytes.
        chunks.last_mut().unwrap().push(4);
        if split_inside {
            chunks.push(vec![]);
        }
        chunks.last_mut().unwrap().push(5);
        if split_after {
            chunks.push(vec![]);
        }
    }
    let response = compare(json!({
        "property": "decode_stream", "fixture": "bytelevel_utf8_split",
        "chunks": chunks, "special": special,
    }));
    assert_eq!(response["actual"], response["expected"]);
}

//===----------------------------------------------------------------------===//
// Open parity gaps (kept as executable documentation)
//===----------------------------------------------------------------------===//

fn unicode_word_class_chars() -> impl Gen<Value = (&'static str, bool)> {
    (
        gens::pick_from(vec!["x²", "Ⓐb", "½", "①", "₂"]),
        gens::bool(),
    )
}

/// OPEN: Rust regex `\w` is `Alphabetic | M | Nd | Pc | Join_Control`; the
/// vendored coarse category tables treat other-number chars as word chars and
/// Other_Alphabetic symbols as non-word. See docs/EPHYRA_FINDINGS.md finding 2.
#[ephyra::test(gen = unicode_word_class_chars())]
#[ignore = "open parity gap: coarse \\w categories (docs/EPHYRA_FINDINGS.md finding 2)"]
fn whitespace_word_classes_match_reference(input: (&str, bool)) {
    let (text, special) = input;
    let response = encode("minimal_wordpiece", text, special);
    assert_encode_parity("minimal_wordpiece", text, &response);
}

fn repeated_words() -> impl Gen<Value = (Vec<&'static str>, bool)> {
    let parts = gens::pick_from(vec!["hello", "hel", "llo", "world", "wor", "ld"]);
    (gens::vec(parts).len(4..=24), gens::bool())
}

/// Repeated-input BPE merges were broken on the old v0.8.2 base; this is green
/// on current `main`.
#[ephyra::test(gen = repeated_words())]
fn bpe_repeated_input_matches_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let text = parts.concat();
    let response = encode("bpe_bytelevel_minimal", &text, special);
    assert_encode_parity("bpe_bytelevel_minimal", &text, &response);
}

fn special_token_texts() -> impl Gen<Value = (Vec<&'static str>, bool)> {
    let parts = gens::pick_from(vec!["a", "hello", "!", " ", "<|end", "oftext|>"]);
    (gens::vec(parts).len(0..=3), gens::bool())
}

/// OPEN: tokens matched from `added_tokens` get a zero-width offset and a
/// special-tokens mask of 1, while the reference reports the matched span and
/// a mask of 0. Minimized counterexample: `<|endoftext|>`.
#[ephyra::test(gen = special_token_texts())]
#[ignore = "open parity gap: added-token offsets/masks (docs/EPHYRA_FINDINGS.md finding 3)"]
fn bpe_special_token_metadata_matches_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let special_token = ["<", "|", "endoftext", "|", ">"].concat();
    let text = format!("{}{special_token}", parts.concat());
    let response = encode("bpe_bytelevel_minimal", &text, special);
    assert_encode_parity("bpe_bytelevel_minimal", &text, &response);
}

/// OPEN: Metaspace offsets stay in transform-buffer coordinates (the
/// metaspace marker is 3 bytes) and UNK tokens report the literal `<unk>`
/// vocabulary string. Minimized counterexample: `a\u{2003}b`.
#[ephyra::test(gen = words())]
#[ignore = "open parity gap: Metaspace offsets in transform-buffer coordinates (docs/EPHYRA_FINDINGS.md finding 4)"]
fn metaspace_offsets_match_reference(input: (Vec<&str>, bool)) {
    let (parts, special) = input;
    let text = parts.concat();
    let response = encode("unigram_sequence_normalizer_utf8", &text, special);
    assert_encode_parity("unigram_sequence_normalizer_utf8", &text, &response);
}
