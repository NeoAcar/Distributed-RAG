#!/usr/bin/env bash
set -eu
mkdir -p data/raw data/encoder
download() {
  if [ ! -s "$2" ]; then
    curl -fLsS --retry 5 --retry-all-errors --connect-timeout 25 --speed-time 90 --speed-limit 1000 -C - -o "$2.part" "https://huggingface.co/$1"
    mv "$2.part" "$2"
  fi
}
data=datasets/BeIR/msmarco/resolve/a918e0d11a77ed33f42f29d98340b655593b96ad
model=sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
download "$data/corpus/corpus-00000-of-00001.parquet" data/raw/corpus.parquet &
corpus_pid=$!
download "$data/queries/queries-00000-of-00001.parquet" data/raw/queries.parquet
download datasets/BeIR/msmarco-qrels/resolve/253fbf8a3f8d4a0932b63882b5162bedc84779f5/dev.tsv data/raw/dev.tsv
for f in config.json vocab.txt tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
  download "$model/$f" "data/encoder/$f"
done
wait "$corpus_pid"
echo '57d6fc19851d4a363fff8b3e9acb0b549d97d4b141bd2aedd1522149dfeb8bd6  data/raw/corpus.parquet' | sha256sum -c -
