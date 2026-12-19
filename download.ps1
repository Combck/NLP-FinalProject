$ErrorActionPreference = "Stop"
$cfg = Get-Content -LiteralPath "$PSScriptRoot\config.json" -Raw -Encoding UTF8 | ConvertFrom-Json
hf download $cfg.qe[0] README.md data/train-00000-of-00001.parquet data/test-00000-of-00001.parquet --repo-type dataset --revision $cfg.qe[1]
if ($LASTEXITCODE) {exit $LASTEXITCODE}
hf download $cfg.qnli[0] README.md qnli/train-00000-of-00001.parquet qnli/validation-00000-of-00001.parquet qnli/test-00000-of-00001.parquet --repo-type dataset --revision $cfg.qnli[1]
if ($LASTEXITCODE) {exit $LASTEXITCODE}
hf download $cfg.minilm[0] model.safetensors config.json config_sentence_transformers.json modules.json 1_Pooling/config.json sentence_bert_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt README.md --revision $cfg.minilm[1]
if ($LASTEXITCODE) {exit $LASTEXITCODE}
hf download $cfg.roberta[0] --revision $cfg.roberta[1] model.safetensors config.json vocab.json merges.txt tokenizer.json tokenizer_config.json README.md
if ($LASTEXITCODE) {exit $LASTEXITCODE}
