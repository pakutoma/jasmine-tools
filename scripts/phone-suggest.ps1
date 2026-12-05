[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Reading,
    [string] $Left = '',
    [string] $Assets,
    [string] $JasmineRoot,
    [Parameter(Mandatory)] [string] $Pack,
    [Parameter(Mandatory)] [string] $Connection,
    [string] $Model,
    [string] $ConverterJar,
    [string] $Release = (Join-Path $PSScriptRoot '../runtime/completion/release/selection.json'),
    [ValidateSet('auto', 'go', 'java')] [string] $Runtime = 'auto',
    [ValidatePattern('^[a-fA-F0-9]{64}$')] [string] $ConverterJarSHA256
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$releasePath = (Resolve-Path -LiteralPath $Release).Path
if (-not $Assets) {
    if ($JasmineRoot) {
        $Assets = Join-Path $JasmineRoot 'app/src/main/assets'
    } else {
        throw 'Specify -Assets (dictionary assets directory) or -JasmineRoot'
    }
}
$useJava = ($Runtime -eq 'java') -or ($Runtime -eq 'auto' -and $JasmineRoot -and $ConverterJar)
if ($useJava) {
    if (-not $JasmineRoot -or -not $ConverterJar) {
        throw 'Java runtime mode requires -JasmineRoot and -ConverterJar'
    }
    $work = [IO.Directory]::CreateTempSubdirectory('jasmine-suggest-').FullName
    $query = Join-Path $work 'query.jsonl'
    $lattice = Join-Path $work 'lattice.jsonl'
    $output = Join-Path $work 'suggestions.jsonl'
    try {
        @{id='query'; left=$Left; reading=$Reading} | ConvertTo-Json -Compress | Set-Content -Encoding utf8NoBOM -LiteralPath $query
        Push-Location $root
        try {
            & go run ./cmd/jasmine-conversion completion-replay -requests $query -out $lattice -assets $Assets -min-input 3 | Out-Null
            if ($LASTEXITCODE) { throw 'Observed-lattice generation failed' }
            $pin = if ($ConverterJarSHA256) { @('-ConverterJarSHA256', $ConverterJarSHA256) } else { @() }
            $modelArg = if ($Model) { @('-Model', $Model) } else { @() }
            & pwsh -NoProfile -File (Join-Path $root 'training/completion/candidates.ps1') -JasmineRoot $JasmineRoot -Pack $Pack -Connection $Connection -ConverterJar $ConverterJar -Lattices $lattice -Out $output -ReleaseConfig $releasePath @modelArg @pin
            if ($LASTEXITCODE) { throw 'Phone candidate ranking failed' }
            (Get-Content -LiteralPath $output -Raw | ConvertFrom-Json).steps[-1].candidates
        } finally { Pop-Location }
    } finally {
        foreach ($file in @($query,$lattice,$output)) { if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file } }
        [IO.Directory]::Delete($work)
    }
    return
}

Push-Location $root
try {
    $modelArgs = if ($Model) { @('-model', $Model) } else { @() }
    $raw = & go run ./cmd/jasmine-conversion completion-suggest -reading $Reading -left $Left -assets $Assets -packed-dir $Pack -conn $Connection -release $releasePath -min-input 3 @modelArgs
    if ($LASTEXITCODE) { throw 'Phone candidate ranking failed' }
    @($raw | ConvertFrom-Json)
} finally { Pop-Location }
