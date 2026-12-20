$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot 'runtime'
$models = Join-Path $PSScriptRoot 'models'
New-Item -ItemType Directory -Force -Path $runtime, $models | Out-Null

function Download-File($url, $path) {
    if (Test-Path -LiteralPath $path) { return }
    $partial = "$path.part"
    & curl.exe -L --fail --retry 3 --continue-at - --output $partial $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
    Move-Item -LiteralPath $partial -Destination $path
}

$release = 'https://github.com/ggml-org/llama.cpp/releases/download/b13099'
foreach ($archive in @('llama-b13099-bin-win-cuda-13.5-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip')) {
    $required = if ($archive.StartsWith('llama-')) { 'llama-server.exe' } else { 'cublas64_13.dll' }
    if (-not (Test-Path -LiteralPath (Join-Path $runtime $required))) {
        $zip = Join-Path $runtime $archive
        Download-File "$release/$archive" $zip
        Expand-Archive -LiteralPath $zip -DestinationPath $runtime -Force
        Remove-Item -LiteralPath $zip
    }
}

$hf = 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88'
$name = 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS'
Download-File "$hf/$name-00001-of-00002.gguf" (Join-Path $models "$name-00001-of-00002.gguf")
Download-File "$hf/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" (Join-Path $models "$name-00002-of-00002.gguf")
if ((Get-Item (Join-Path $models "$name-00001-of-00002.gguf")).Length -ne 15537914144 -or
    (Get-Item (Join-Path $models "$name-00002-of-00002.gguf")).Length -ne 21760487616) {
    throw 'Unexpected GGUF file size. Check the model files.'
}
Write-Host 'Qwen4 runtime and model weights are ready.'
