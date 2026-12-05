param(
    [Parameter(Mandatory)] [string] $ConverterJar,
    [Parameter(Mandatory)] [string] $Frozen,
    [Parameter(Mandatory)] [string] $Pool,
    [Parameter(Mandatory)] [string] $Work,
    [Parameter(Mandatory)] [string] $PhonePack,
    [Parameter(Mandatory)] [string] $Serial,
    [string] $AndroidSDK = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } else { "$env:LOCALAPPDATA/Android/Sdk" }),
    [string] $BuildToolsVersion,
    [string] $CompilePlatform,
    [string] $GradleCache = $(if ($env:GRADLE_USER_HOME) { Join-Path $env:GRADLE_USER_HOME 'caches/modules-2/files-2.1' } else { Join-Path $env:USERPROFILE '.gradle/caches/modules-2/files-2.1' }),
    [string] $KotlinStdlibJar,
    [string] $GsonJar,
    [int] $Passes = 5,
    [string] $Lattices,
    [string] $Connection
)
# Runs as the adb shell user. The existing pack is read-only; no IME install or settings change.
$ErrorActionPreference = 'Stop'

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
$adb = Join-Path $AndroidSDK 'platform-tools/adb.exe'
if (-not (Test-Path -LiteralPath $adb)) { $adb = Join-Path $AndroidSDK 'platform-tools/adb' }
if (-not $BuildToolsVersion) {
    $btDir = Join-Path $AndroidSDK 'build-tools'
    $latestBt = @(Get-ChildItem -LiteralPath $btDir -Directory | Sort-Object Name -Descending) | Select-Object -First 1
    if (-not $latestBt) { throw "No Android build-tools found under $btDir" }
    $BuildToolsVersion = $latestBt.Name
}
$d8 = Join-Path $AndroidSDK "build-tools/$BuildToolsVersion/d8.bat"
if (-not (Test-Path -LiteralPath $d8)) { $d8 = Join-Path $AndroidSDK "build-tools/$BuildToolsVersion/d8" }
if (-not $CompilePlatform) {
    $plDir = Join-Path $AndroidSDK 'platforms'
    $latestPl = @(Get-ChildItem -LiteralPath $plDir -Directory -Filter 'android-*' | Sort-Object Name -Descending) | Select-Object -First 1
    if (-not $latestPl) { throw "No Android SDK platforms found under $plDir" }
    $CompilePlatform = $latestPl.Name
}
$androidJar = Join-Path $AndroidSDK "platforms/$CompilePlatform/android.jar"

function AdbRun {
    & $adb -s $Serial @args
    if ($LASTEXITCODE) { throw "adb exited $LASTEXITCODE" }
}
$classes = Join-Path $Work 'classes'
New-Item -ItemType Directory -Force -Path $classes | Out-Null
$cp = @($stdlib,$gson,$ConverterJar) -join [IO.Path]::PathSeparator
$runtime = @('CompletionRanking.java','PhoneSuggestions.java','CompletionRelease.java') |
    ForEach-Object { Join-Path $PSScriptRoot "../../runtime/completion/$_" }
& javac --release 17 -encoding UTF-8 -cp $cp -d $classes @runtime (Join-Path $PSScriptRoot 'CompletionLatency.java') (Join-Path $PSScriptRoot 'CompletionCandidates.java') (Join-Path $PSScriptRoot 'CompletionPathLatency.java')
if ($LASTEXITCODE) {throw 'javac failed'}
$harness = Join-Path $Work 'harness.jar'
& jar --create --file $harness -C $classes .
if ($LASTEXITCODE) {throw 'jar failed'}
$dex = Join-Path $Work 'benchmark.jar'
& $d8 --release --min-api 28 --lib $androidJar --output $dex $harness $ConverterJar $stdlib $gson
if ($LASTEXITCODE) {throw 'D8 failed'}
$runId = [guid]::NewGuid().ToString('N').Substring(0,12)
$remote = "/data/local/tmp/jasmine-completion-$runId"
AdbRun shell mkdir -p "$remote/models"
AdbRun push $dex "$remote/benchmark.jar"
AdbRun push $Pool "$remote/pool.jsonl"
if (Test-Path -LiteralPath (Join-Path $Frozen 'comparison.json')) {
    AdbRun push (Join-Path $Frozen 'comparison.json') "$remote/comparison.json"
    $spec = Get-Content -LiteralPath (Join-Path $Frozen 'comparison.json') -Raw | ConvertFrom-Json
    $weights = $spec.policies.psobject.Properties.Value | ForEach-Object { $_.model } | Where-Object { $_ } | Sort-Object -Unique
    foreach ($m in $weights) {
        if ($m -notmatch '^models/[A-Za-z0-9._-]+$') {throw "Unexpected model path $m"}
        AdbRun push (Join-Path $Frozen $m) "$remote/$m"
    }
} else {
    AdbRun push (Join-Path $Frozen 'operating-points.json') "$remote/operating-points.json"
    $spec = Get-Content -LiteralPath (Join-Path $Frozen 'operating-points.json') -Raw | ConvertFrom-Json
    foreach ($variant in 'C','D0','D1') {
        $m = $spec.models.$variant.model
        AdbRun push (Join-Path $Frozen "models/$m") "$remote/models/$m"
    }
}
AdbRun shell chmod 444 "$remote/benchmark.jar"
AdbRun shell "CLASSPATH=$remote/benchmark.jar app_process /system/bin CompletionLatency $PhonePack $remote $remote/pool.jsonl $Passes $remote/parity.jsonl" |
    Tee-Object (Join-Path $Work 'latency-android.json')
AdbRun pull "$remote/parity.jsonl" (Join-Path $Work 'parity-android.jsonl')
if ($Lattices) {
    if (!$Connection) {throw 'Supply the connection matrix for live-path timing'}
    AdbRun push $Lattices "$remote/live-lattices.jsonl"
    AdbRun push $Connection "$remote/connection.bin"
    AdbRun push (Join-Path (Split-Path $Connection) 'connection.json') "$remote/connection.json"
    AdbRun shell "CLASSPATH=$remote/benchmark.jar app_process /system/bin CompletionPathLatency $PhonePack $remote $remote/connection.bin $remote/live-lattices.jsonl $Passes $remote/live-parity.jsonl" | Tee-Object (Join-Path $Work 'live-latency-android.json')
    AdbRun pull "$remote/live-parity.jsonl" (Join-Path $Work 'live-parity-android.jsonl')
    & uv -q run --isolated --python 3.10 --with lightgbm==4.6.0 python (Join-Path $PSScriptRoot 'verify_phone.py') --pool $Pool --config $Frozen --native (Join-Path $Work 'parity-android.jsonl') --peer (Join-Path $Work 'live-parity-android.jsonl')
    if ($LASTEXITCODE) {throw 'live Android candidate orders differ'}
}
Set-Content -LiteralPath (Join-Path $Work 'device-directory.txt') -Value $remote
