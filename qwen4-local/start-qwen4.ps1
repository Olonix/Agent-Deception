param(
    [ValidateRange(1, 65535)] [int]$Port = 8094,
    [ValidateRange(8192, 262144)] [int]$Context = 32768,
    [ValidateRange(0, 4096)] [int]$ExpertCacheMiB = 1024
)

$ErrorActionPreference = 'Stop'
$server = Join-Path $PSScriptRoot 'runtime/llama-server.exe'
$model = Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
$ngram = Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'
foreach ($file in @($server, $model, $ngram)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
}

& $server --model $model --host 127.0.0.1 --port $Port `
    --ctx-size $Context --parallel 1 --jinja `
    --device CUDA0 --n-gpu-layers 99 --fit off `
    --n-cpu-moe 40 --moe-cache-mib $ExpertCacheMiB --moe-cache-cpu-share 0.90 `
    --load-mode mmap --lazy-mode on `
    --override-tensor 'per_layer_token_embd=CPU,token_embd.weight=CPU' `
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 0 `
    --batch-size 1024 --ubatch-size 256 --threads 8 --threads-batch 16
exit $LASTEXITCODE
