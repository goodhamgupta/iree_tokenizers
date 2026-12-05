defmodule IREETokenizers.ParityRegressionTest do
  @moduledoc """
  Regressions for fixes driven by the parity-monitor issues and the ephyra audit.
  """

  use ExUnit.Case, async: true

  alias IREE.Tokenizers.{EncodeStream, Tokenizer}
  alias Tokenizers.Encoding, as: HFEncoding
  alias Tokenizers.Tokenizer, as: HFTokenizer

  defp fixture_path(name), do: Path.join([__DIR__, "..", "fixtures", name])

  defp pair(name) do
    path = fixture_path(name)
    {:ok, iree} = Tokenizer.from_file(path)
    {:ok, hf} = HFTokenizer.from_file(path)
    {iree, hf}
  end

  # Per-codepoint streaming must pick the same special token as one-shot
  # encoding even when tokens share a prefix (`<tool_call>` / `<arg_value>`).
  test "streams added tokens consistently" do
    {iree, hf} = pair("added_token_stream_minimal.json")

    for text <- ["a<tool_call>b", "<tool_call>", "a<unk>b", "a<arg_value>b"] do
      {:ok, actual} = Tokenizer.encode(iree, text, add_special_tokens: false)
      {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)
      assert actual.ids == HFEncoding.get_ids(expected), inspect(text)
      assert actual.tokens == HFEncoding.get_tokens(expected), inspect(text)

      {:ok, stream} = EncodeStream.new(iree, add_special_tokens: false)

      chunks =
        for <<byte <- text>> do
          {:ok, ids} = EncodeStream.feed(stream, <<byte>>)
          ids
        end

      {:ok, suffix} = EncodeStream.finalize(stream)
      assert List.flatten(chunks) ++ suffix == actual.ids, inspect(text)
    end
  end

  # `\p{Han}` is rewritten to literal CJK ranges. A broken rewrite that leaves
  # `\uXXXX` escapes in the class makes `-` match as a Han character and
  # changes `a-b` from `["a", "-b"]` to `["a", "-", "b"]`.
  test "\\p{Han} range rewrite does not swallow hyphens" do
    {iree, hf} = pair("han_split_minimal.json")

    for text <- ["a-b", "-b", "日-a", "日本語-a", "x-日"] do
      {:ok, actual} = Tokenizer.encode(iree, text, add_special_tokens: false)
      {:ok, expected} = HFTokenizer.encode(hf, text, add_special_tokens: false)
      assert actual.ids == HFEncoding.get_ids(expected), inspect(text)
      assert actual.tokens == HFEncoding.get_tokens(expected), inspect(text)
    end
  end
end
