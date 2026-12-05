param(
    [Parameter(Mandatory)] [string] $JasmineRoot,
    [Parameter(Mandatory)] [string] $Pack,
    [Parameter(Mandatory)] [string] $Connection,
    [Parameter(Mandatory)] [string] $Lattices,
    [Parameter(Mandatory)] [string] $Out,
    [Parameter(Mandatory)] [string] $ConverterJar,
    [ValidatePattern('^[a-fA-F0-9]{64}$')] [string] $ConverterJarSHA256,
    [string] $Model = (Join-Path $Pack 'model.txt'),
    [string] $GradleCache = $(if ($env:GRADLE_USER_HOME) { Join-Path $env:GRADLE_USER_HOME 'caches/modules-2/files-2.1' } else { Join-Path $env:USERPROFILE '.gradle/caches/modules-2/files-2.1' }),
    [string] $KotlinStdlibJar,
    [string] $GsonJar,
    [switch] $History,
    [switch] $Confidence,
    [string] $ReleaseConfig
)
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
$dir = Join-Path $JasmineRoot 'app/src/main/java/net/pakutoma/jasmine/converter/jasmine_conversion'
$sources = @('JasmineConversionDraftConverter','JasmineConversionTables','LightGbmModel',
             'JasmineConversionNativeMadvise','JasmineConversionProfiler') |
           ForEach-Object { Join-Path $dir "$_.kt" }
$manifest = "$ConverterJar.sources.json"
if ($ConverterJarSHA256) {
    # An experiment can continue using its previously recorded binary while the upstream
    # checkout changes. A pinned invocation never builds or replaces that binary.
    if ((Get-FileHash -LiteralPath $ConverterJar -Algorithm SHA256).Hash -ne $ConverterJarSHA256) {
        throw "Converter JAR differs from the recorded experiment artifact"
    }
} else {
    $sourceList = @(Get-FileHash -Algorithm SHA256 -LiteralPath $sources | Select-Object Path,Hash)
}
if (!$ConverterJarSHA256 -and (Test-Path -LiteralPath $ConverterJar)) {
    $record = @(Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json)
    if (Compare-Object $record $sourceList -Property Path,Hash) {
        throw "Converter source changed. Build to a new -ConverterJar path."
    }
}
if (-not (Test-Path -LiteralPath $ConverterJar)) {
    $compiler = @(
        (Resolve-CachedJar 'org.jetbrains.kotlin' 'kotlin-compiler-embeddable' '2.1.21')
        $stdlib
        (Resolve-CachedJar 'org.jetbrains.kotlin' 'kotlin-script-runtime' '2.1.21')
        (Resolve-CachedJar 'org.jetbrains.kotlin' 'kotlin-reflect' '1.6.10')
        (Resolve-CachedJar 'org.jetbrains.kotlin' 'kotlin-daemon-embeddable' '2.1.21')
        (Resolve-CachedJar 'org.jetbrains.intellij.deps' 'trove4j' '1.0.20200330')
        (Resolve-CachedJar 'org.jetbrains.kotlinx' 'kotlinx-coroutines-core-jvm' '1.8.0')
        (Resolve-CachedJar 'org.jetbrains' 'annotations' '13.0')
    ) -join [IO.Path]::PathSeparator
    & java -cp $compiler org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib -jvm-target 17 -cp $stdlib -d $ConverterJar @sources
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $sourceList | ConvertTo-Json | Set-Content -Encoding utf8 $manifest
}
$cp = @($ConverterJar,$stdlib,$gson) -join [IO.Path]::PathSeparator
$runtime = @('CompletionRanking.java','PhoneSuggestions.java','CompletionRelease.java') | ForEach-Object { Join-Path $PSScriptRoot "../../runtime/completion/$_" }
$dependencies = @($runtime) + @($ConverterJar,$stdlib,$gson)
$sourceHash = ((Get-FileHash -LiteralPath $dependencies -Algorithm SHA256) | ForEach-Object { $_.Hash.Substring(0,12) }) -join '-'
$classes = Join-Path (Split-Path $ConverterJar) "completion-classes-$sourceHash"
if (!(Test-Path -LiteralPath (Join-Path $classes 'net/pakutoma/jasmine/completion/CompletionRelease.class'))) {
    New-Item -ItemType Directory -Path $classes -Force | Out-Null
    & javac --release 17 -encoding UTF-8 -cp $cp -d $classes @runtime
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
}
$cp = @($classes,$cp) -join [IO.Path]::PathSeparator
$extra = @()
if ($Confidence) {
    if ($History -or $ReleaseConfig) { throw '-Confidence requires cold candidate generation' }
    $extra = @('confidence')
}
if ($History) { $extra = @('history') }
if ($ReleaseConfig) {
    if ($History) { throw '-History operates on completed cold pools' }
    $extra = @('suggest',$ReleaseConfig)
}
& java -Xmx3g -cp $cp (Join-Path $PSScriptRoot 'CompletionCandidates.java') $Pack $Model $Connection $Lattices $Out @extra
exit $LASTEXITCODE
