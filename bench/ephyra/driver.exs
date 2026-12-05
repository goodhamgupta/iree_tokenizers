alias IREE.Tokenizers.{DecodeStream, EncodeStream, Tokenizer}
alias Tokenizers.Encoding, as: ReferenceEncoding
alias Tokenizers.Tokenizer, as: ReferenceTokenizer

defmodule IREE.Ephyra.Driver do
  @fixtures Path.expand("../../test/fixtures", __DIR__)

  def run do
    tokenizers =
      Map.new(
        [
          "minimal_wordpiece",
          "minimal_wordpiece_padded",
          "minimal_wordpiece_left_truncation",
          "bpe_bytelevel_minimal",
          "bytelevel_utf8_split",
          "unigram_sequence_normalizer_utf8"
        ],
        fn name ->
          path = Path.join(@fixtures, name <> ".json")
          {:ok, tokenizer} = Tokenizer.from_file(path)
          {:ok, reference} = ReferenceTokenizer.from_file(path)
          {name, {tokenizer, reference}}
        end
      )

    IO.stream(:stdio, :line)
    |> Enum.each(fn line ->
      if dump = System.get_env("IREE_EPHYRA_DUMP_REQUEST") do
        File.write!(dump, line, [:append])
      end

      request = Jason.decode!(line)
      {tokenizer, reference} = Map.fetch!(tokenizers, request["fixture"])
      {actual, expected} = compare(request, tokenizer, reference)
      IO.puts(Jason.encode!(%{actual: actual, expected: expected}))
    end)
  end

  defp compare(
         %{"property" => "encode", "text" => text, "special" => special},
         tokenizer,
         reference
       ) do
    opts = [add_special_tokens: special, track_offsets: true]

    actual =
      case Tokenizer.encode(tokenizer, text, opts) do
        {:ok, encoding} ->
          %{
            ids: encoding.ids,
            tokens: encoding.tokens,
            offsets: Enum.map(encoding.offsets, &Tuple.to_list/1),
            attention: encoding.attention_mask,
            special: encoding.special_tokens_mask,
            types: encoding.type_ids
          }

        {:error, reason} ->
          %{error: inspect(reason)}
      end

    expected =
      case ReferenceTokenizer.encode(reference, text, add_special_tokens: special) do
        {:ok, encoding} ->
          %{
            ids: ReferenceEncoding.get_ids(encoding),
            tokens: ReferenceEncoding.get_tokens(encoding),
            offsets: Enum.map(ReferenceEncoding.get_offsets(encoding), &Tuple.to_list/1),
            attention: ReferenceEncoding.get_attention_mask(encoding),
            special: ReferenceEncoding.get_special_tokens_mask(encoding),
            types: ReferenceEncoding.get_type_ids(encoding)
          }

        {:error, reason} ->
          %{error: inspect(reason)}
      end

    {actual, expected}
  end

  defp compare(
         %{"property" => "encode_stream", "chunks" => chunks, "special" => special},
         tokenizer,
         _reference
       ) do
    opts = [add_special_tokens: special]

    expected =
      case Tokenizer.encode(tokenizer, Enum.join(chunks), opts) do
        {:ok, encoding} -> encoding.ids
        {:error, reason} -> %{error: inspect(reason)}
      end

    actual =
      with {:ok, stream} <- EncodeStream.new(tokenizer, opts) do
        case stream_chunks(stream, EncodeStream, chunks) do
          {:ok, outputs} -> Enum.concat(outputs)
          {:error, reason} -> %{error: inspect(reason)}
          other -> %{error: inspect(other)}
        end
      else
        {:error, reason} -> %{error: inspect(reason)}
      end

    {actual, expected}
  end

  defp compare(
         %{"property" => "decode_stream", "chunks" => chunks, "special" => special},
         tokenizer,
         _reference
       ) do
    opts = [skip_special_tokens: special]

    expected =
      case Tokenizer.decode(tokenizer, Enum.concat(chunks), opts) do
        {:ok, text} -> text
        {:error, reason} -> %{error: inspect(reason)}
      end

    actual =
      with {:ok, stream} <- DecodeStream.new(tokenizer, opts) do
        case stream_chunks(stream, DecodeStream, chunks) do
          {:ok, outputs} -> IO.iodata_to_binary(outputs)
          {:error, reason} -> %{error: inspect(reason)}
          other -> %{error: inspect(other)}
        end
      else
        {:error, reason} -> %{error: inspect(reason)}
      end

    {actual, expected}
  end

  defp stream_chunks(stream, module, chunks) do
    with {:ok, emitted} <- feed_all(stream, module, chunks, []),
         {:ok, suffix} <- module.finalize(stream),
         :already_finalized <- double_finalize(module, stream) do
      {:ok, emitted ++ [suffix]}
    end
  end

  defp feed_all(_stream, _module, [], acc), do: {:ok, Enum.reverse(acc)}

  defp feed_all(stream, module, [chunk | rest], acc) do
    case module.feed(stream, chunk) do
      {:ok, output} -> feed_all(stream, module, rest, [output | acc])
      {:error, reason} -> {:error, reason}
    end
  end

  defp double_finalize(module, stream) do
    case module.finalize(stream) do
      {:error, {:invalid_argument, "stream already finalized"}} -> :already_finalized
      {:ok, _ids} -> :finalized_twice_without_error
      {:error, reason} -> {:error, reason}
    end
  end
end

IREE.Ephyra.Driver.run()
