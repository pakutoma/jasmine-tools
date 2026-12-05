param(
    [Parameter(Mandatory)] [string] $ConverterJar,
    [Parameter(Mandatory)] [string] $Frozen,
    [Parameter(Mandatory)] [string] $Pool,
    [Parameter(Mandatory)] [string] $Pack,
    [Parameter(Mandatory)] [string] $Out,
    [int] $Passes=5,
    [string] $Lattices,
    [string] $Connection,
    [string] $GradleCache = $(if ($env:GRADLE_USER_HOME) { Join-Path $env:GRADLE_USER_HOME 'caches/modules-2/files-2.1' } else { Join-Path $env:USERPROFILE '.gradle/caches/modules-2/files-2.1' }),
    [string] $KotlinStdlibJar,
    [string] $GsonJar
)
$ErrorActionPreference='Stop'

function Resolve-CachedJar([string] $group, [string] $artifact, [string] $preferredVersion = '', [string] $explicitPath = '') {
    if ($explicitPath) {
        if (-not (Test-Path -LiteralPath $explicitPath)) { throw "Specified JAR not found: $explicitPath" }
        return (Resolve-Path -LiteralPath $explicitPath).Path
    }
    $artifactDir = Join-Path $GradleCache "$group/$artifact"
    if (-not (Test-Path -LiteralPath $artifactDir)) {
        throw "Gradle cache directory not found for ${group}:${artifact}: $artifactDir (pass -GradleCache or explicit JAR path)"
    }
    if ($preferredVersion) {
        $preferredDir = Join-Path $artifactDir $preferredVersion
        if (Test-Path -LiteralPath $preferredDir) {
            $files = @(Get-ChildItem -LiteralPath $preferredDir -Recurse -File -Filter "$artifact-$preferredVersion.jar")
            if ($files.Count -eq 1) { return $files[0].FullName }
            if ($files.Count -gt 1) { throw "Expected one cached $artifact-$preferredVersion.jar in $preferredDir, found $($files.Count)" }
        }
    }
    $versions = @(Get-ChildItem -LiteralPath $artifactDir -Directory | Sort-Object Name -Descending)
    foreach ($v in $versions) {
        $files = @(Get-ChildItem -LiteralPath $v.FullName -Recurse -File -Filter "$artifact-$($v.Name).jar")
        if ($files.Count -eq 1) { return $files[0].FullName }
    }
    throw "Could not find a unique cached JAR for ${group}:${artifact} under $artifactDir"
}

$stdlib = Resolve-CachedJar 'org.jetbrains.kotlin' 'kotlin-stdlib' '2.1.21' $KotlinStdlibJar
$gson = Resolve-CachedJar 'com.google.code.gson' 'gson' '2.11.0' $GsonJar
if(Test-Path -LiteralPath $Out){throw 'Use a new benchmark output directory'}
$classes=Join-Path $Out 'classes'
New-Item -ItemType Directory $classes -Force|Out-Null
$cp=@($ConverterJar,$stdlib,$gson) -join [IO.Path]::PathSeparator
$runtime = @('CompletionRanking.java','CompletionRelease.java','PhoneSuggestions.java') | ForEach-Object { Join-Path $PSScriptRoot "../../runtime/completion/$_" }
$bench = @('CompletionLatency.java','CompletionCandidates.java','CompletionPathLatency.java') | ForEach-Object { Join-Path $PSScriptRoot $_ }
& javac --release 17 -encoding UTF-8 -cp $cp -d $classes @runtime @bench
if($LASTEXITCODE){throw 'javac failed'}
$cp=@($classes,$cp) -join [IO.Path]::PathSeparator
& java -Xmx2g -cp $cp CompletionLatency $Pack $Frozen $Pool $Passes (Join-Path $Out 'parity.jsonl') > (Join-Path $Out 'latency-windows.json')
if($LASTEXITCODE){throw 'latency measurement failed'}
& uv -q run --isolated --python 3.10 --with lightgbm==4.6.0 python (Join-Path $PSScriptRoot 'verify_phone.py') --pool $Pool --config $Frozen --native (Join-Path $Out 'parity.jsonl') > (Join-Path $Out 'parity-check.log')
if($LASTEXITCODE){throw 'rank parity failed'}
if ($Lattices) {
    if (!$Connection) {throw 'Supply the connection matrix for live-path timing'}
    & java -Xmx2g -cp $cp CompletionPathLatency $Pack $Frozen $Connection $Lattices $Passes (Join-Path $Out 'live-parity.jsonl') > (Join-Path $Out 'live-latency-windows.json')
    if ($LASTEXITCODE) {throw 'live conversion and ranking measurement failed'}
    & uv -q run --isolated --python 3.10 --with lightgbm==4.6.0 python (Join-Path $PSScriptRoot 'verify_phone.py') --pool $Pool --config $Frozen --native (Join-Path $Out 'parity.jsonl') --peer (Join-Path $Out 'live-parity.jsonl')
    if ($LASTEXITCODE) {throw 'live Windows candidate orders differ'}
}
Get-Content -Raw -LiteralPath (Join-Path $Out 'latency-windows.json')
