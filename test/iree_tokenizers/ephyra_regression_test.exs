defmodule IREETokenizers.EphyraRegressionTest do
  @moduledoc """
  Regressions for parity bugs found by the ephyra property tests in
  `bench/ephyra/tests/parity.rs`.

  See `docs/EPHYRA_FINDINGS.md` for the counterexamples and open gaps.
  """

  use ExUnit.Case, async: true

  alias IREE.Tokenizers.Tokenizer
  alias Tokenizers.Encoding, as: HFEncoding
  alias Tokenizers.Tokenizer, as: HFTokenizer

  @moduletag :ephyra

  defp fixture_path(name) do
    Path.join([__DIR__, "..", "fixtures", name])
  end

  defp pair(name) do
    path = fixture_path(name)
    {:ok, iree} = Tokenizer.from_file(path)
    {:ok, hf} = HFTokenizer.from_file(path)
    {iree, hf}
  end

  # Finding 1: the vendored Whitespace pre-tokenizer only split on ASCII
  # whitespace. HuggingFace's `Whitespace` implements `\w+|[^\w\s]+`, so
  # punctuation is a separate segment (and therefore a separate token/UNK).
  test "wordpiece splits punctuation into its own UNK token" do
    {iree, hf} = pair("minimal_wordpiece.json")

    for text <- ["hello.", "world!", "hello..", "helloX", "."] do
      {:ok, actual} =
        Tokenizer.encode(iree, text, add_special_tokens: false, track_offsets: true)

      {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)

      assert actual.ids == HFEncoding.get_ids(expected), inspect(text)
      assert actual.tokens == HFEncoding.get_tokens(expected), inspect(text)
      assert actual.offsets == HFEncoding.get_offsets(expected), inspect(text)
    end
  end

  # `Whitespace` uses the Unicode White_Space property.
  test "wordpiece splits on unicode whitespace" do
    {iree, hf} = pair("minimal_wordpiece.json")
    text = "hello\u2003world"

    {:ok, actual} = Tokenizer.encode(iree, text, add_special_tokens: false)
    {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)

    assert actual.ids == HFEncoding.get_ids(expected)
    assert actual.tokens == HFEncoding.get_tokens(expected)
  end

  # In a `Sequence[Whitespace, Metaspace]` the metaspace marker is injected by
  # a normalizer before segmentation; it must stay attached to the word.
  test "whitespace followed by metaspace keeps the marker attached" do
    {iree, hf} = pair("whitespace_metaspace_sequence.json")

    for text <- ["hello world", "hello  world", " hello", "hello\u2003world"] do
      {:ok, actual} = Tokenizer.encode(iree, text, add_special_tokens: false)
      {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)

      assert actual.ids == HFEncoding.get_ids(expected), inspect(text)
      assert actual.tokens == HFEncoding.get_tokens(expected), inspect(text)
    end
  end

  # `WhitespaceSplit` stays whitespace-only; `Whitespace` is the word-run
  # splitter. Both use the Unicode White_Space property.
  test "whitespace split stays whitespace-only" do
    {iree, hf} = pair("whitespace_split_minimal.json")

    for text <- ["hello world", "hello\u2003world", "hello.world", "hello_1"] do
      {:ok, actual} = Tokenizer.encode(iree, text, add_special_tokens: false)
      {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)

      assert actual.ids == HFEncoding.get_ids(expected), inspect(text)
      assert actual.tokens == HFEncoding.get_tokens(expected), inspect(text)
    end
  end

  # HuggingFace reports the literal unknown-token string for BPE UNK ids; only
  # Unigram reports the surface piece.
  test "bpe unk tokens use the literal unknown token" do
    {iree, hf} = pair("bpe_unk_lexical.json")

    for text <- ["helloX", "X", "hello"] do
      {:ok, actual} = Tokenizer.encode(iree, text, add_special_tokens: false)
      {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)

      assert actual.ids == HFEncoding.get_ids(expected), inspect(text)
      assert actual.tokens == HFEncoding.get_tokens(expected), inspect(text)
    end
  end
end
