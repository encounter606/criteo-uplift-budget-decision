param(
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$rawDirectory = Join-Path $projectRoot 'data\raw'
$fileName = 'criteo-research-uplift-v2.1.csv.gz'
$finalPath = Join-Path $rawDirectory $fileName
$partialPath = $finalPath + '.part'
$expectedSha256 = '2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc'
$downloadUrl = 'https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz'

if (Test-Path -LiteralPath $finalPath) {
    $existingHash = (Get-FileHash -LiteralPath $finalPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($existingHash -ne $expectedSha256) {
        throw 'Existing file hash differs from the publisher hash. The file was preserved; investigate before proceeding.'
    }
    Write-Output "Verified existing file: $finalPath"
    exit 0
}

if ($VerifyOnly) {
    throw "Dataset not downloaded: $finalPath"
}

New-Item -ItemType Directory -Path $rawDirectory -Force | Out-Null
if (Test-Path -LiteralPath $partialPath) {
    throw "A partial file already exists and was preserved: $partialPath"
}

Write-Output "Downloading official dataset to: $partialPath"
try {
    Invoke-WebRequest -Uri $downloadUrl -OutFile $partialPath -TimeoutSec 900 -MaximumRedirection 10
    $downloadedHash = (Get-FileHash -LiteralPath $partialPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($downloadedHash -ne $expectedSha256) {
        throw "SHA256 mismatch. Expected $expectedSha256; received $downloadedHash."
    }
    Move-Item -LiteralPath $partialPath -Destination $finalPath
    Write-Output "Download and SHA256 verification succeeded: $finalPath"
    Write-Output 'Next: build samples with scripts/build_practice_db.py and run scripts/audit_experiment_data.py.'
}
catch {
    Write-Warning "Download or verification failed. Any partial file remains at $partialPath."
    throw
}
