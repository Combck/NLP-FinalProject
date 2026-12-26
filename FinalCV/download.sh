set -euo pipefail
hf download ailsntua/QEvasion --repo-type dataset --revision 3afc18f0b582b3cfdb927822cff57ddc6e871f9c --include 'data/*.parquet'
hf download nyu-mll/glue --repo-type dataset --revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c --include 'qnli/train-*.parquet' 'qnli/validation-*.parquet'
hf download FacebookAI/roberta-large --revision 722cf37b1afa9454edce342e7895e588b6ff1d59 model.safetensors config.json vocab.json merges.txt tokenizer.json tokenizer_config.json
hf download microsoft/deberta-v3-large --revision 64a8c8eab3e352a784c658aef62be1662607476f config.json spm.model tokenizer_config.json
if [[ "${1:-}" == "history" ]]; then
  hf download FacebookAI/roberta-base --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b model.safetensors config.json vocab.json merges.txt tokenizer.json tokenizer_config.json
  hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt
fi
