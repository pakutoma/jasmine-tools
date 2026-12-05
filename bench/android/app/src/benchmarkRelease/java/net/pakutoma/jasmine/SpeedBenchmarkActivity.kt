package net.pakutoma.jasmine

import android.app.Activity
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.TextView
import dagger.hilt.android.EntryPointAccessors
import kotlinx.coroutines.runBlocking
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionDraftConverter
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionPhaseProfiler
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionProfiler
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionTables
import net.pakutoma.jasmine.converter.jasmine_conversion.LightGbmModel
import net.pakutoma.jasmine.ime_service.di.KanaKanjiEngineEntryPoint
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.InputStreamReader
import java.net.Socket
import java.nio.charset.StandardCharsets
import java.util.concurrent.Executors

/**
 * Production-optimized (debuggable=false, minifyEnabled=true) on-device inference speed benchmark
 * harness for Jasmine Android.
 *
 * Protected with android.permission.DUMP (granted to ADB shell, not regular third-party apps),
 * and restricts all input/pack/output paths to app-owned benchmark directories after canonicalization.
 *
 * Launch via adb (typically invoked from scripts/bench_android_speed.py):
 *   adb shell am start -W -n net.pakutoma.jasmine/.SpeedBenchmarkActivity \
 *     --es mode jasmine \
 *     --ez incremental true \
 *     --es input_path /sdcard/Android/data/net.pakutoma.jasmine/files/bench/bench_ajimee_items.jsonl \
 *     --es pack_dir /sdcard/Android/data/net.pakutoma.jasmine/files/bench/5GB \
 *     --es output_path /sdcard/Android/media/net.pakutoma.jasmine/out.json \
 *     --ei warmup 1 \
 *     --ei runs 3
 */
class SpeedBenchmarkActivity : Activity() {

    private data class BenchItem(
        val id: String,
        val left: String,
        val reading: String,
    )

    private lateinit var statusView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        statusView = TextView(this).apply {
            textSize = 16f
            setPadding(32, 64, 32, 32)
            text = "SpeedBenchmarkActivity starting..."
        }
        setContentView(statusView)

        val extFilesDir = getExternalFilesDir(null)
        val benchDir = extFilesDir?.let { File(it, "bench") }
        benchDir?.mkdirs()
        @Suppress("DEPRECATION")
        val mediaDirs = externalMediaDirs?.filterNotNull().orEmpty()
        mediaDirs.firstOrNull()?.mkdirs()
        Log.i(TAG, "Benchmark dirs ready: bench=${benchDir?.absolutePath}, media=${mediaDirs.firstOrNull()?.absolutePath}")

        val mode = intent.getStringExtra("mode") ?: "base"
        val inputPath = intent.getStringExtra("input_path") ?: ""
        val packDir = intent.getStringExtra("pack_dir") ?: ""
        val outputPath = intent.getStringExtra("output_path") ?: ""
        val resultPort = intent.getIntExtra("result_port", 0)
        val incremental = intent.getBooleanExtra("incremental", true)
        val enableProfile = intent.getBooleanExtra("profile", false)
        val enablePhaseProfile = intent.getBooleanExtra("phase_profile", false)
        val includeUserDict = intent.getBooleanExtra("include_user_dict", false)
        val warmup = intent.getIntExtra("warmup", 1)
        val runs = intent.getIntExtra("runs", 3)

        if (inputPath.isEmpty() || (outputPath.isEmpty() && resultPort <= 0)) {
            val msg = "External benchmark dir initialized: ${benchDir?.absolutePath}"
            Log.i(TAG, msg)
            statusView.text = msg
            finish()
            return
        }

        if (extFilesDir == null || benchDir == null) {
            val msg = "External files directory is unavailable"
            Log.e(TAG, msg)
            statusView.text = "ERROR: $msg"
            finish()
            return
        }

        val allowedInputRoots = listOf(benchDir.canonicalFile)
        val allowedOutputRoots = buildList {
            add(benchDir.canonicalFile)
            mediaDirs.forEach { add(it.canonicalFile) }
        }

        fun resolveAndValidate(rawPath: String, allowedRoots: List<File>, label: String): File {
            val f = File(rawPath)
            val resolved = (if (f.isAbsolute) f else File(extFilesDir, rawPath)).canonicalFile
            val ok = allowedRoots.any { root ->
                val rootPath = root.path
                val filePath = resolved.path
                filePath == rootPath || filePath.startsWith(rootPath + File.separator)
            }
            require(ok) {
                "$label path is outside allowed benchmark directories: $resolved (allowed=$allowedRoots)"
            }
            return resolved
        }

        val resolvedInput: File
        val resolvedPack: File?
        val resolvedOutput: File?
        try {
            require(mode == "base" || mode == "jasmine") { "Unsupported mode: $mode" }
            require(warmup >= 0) { "warmup must be >= 0 (got $warmup)" }
            require(runs >= 1) { "runs must be >= 1 (got $runs)" }
            resolvedInput = resolveAndValidate(inputPath, allowedInputRoots, "input_path")
            resolvedPack = if (packDir.isNotEmpty()) resolveAndValidate(packDir, allowedInputRoots, "pack_dir") else null
            resolvedOutput = if (outputPath.isNotEmpty()) resolveAndValidate(outputPath, allowedOutputRoots, "output_path") else null
        } catch (t: Throwable) {
            Log.e(TAG, "Invalid benchmark arguments", t)
            statusView.text = "ERROR: ${t.message}"
            finish()
            return
        }

        val executor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "SpeedBench-Worker")
        }
        executor.execute {
            try {
                runBenchmark(
                    mode = mode,
                    inputFile = resolvedInput,
                    packDir = resolvedPack,
                    outputFile = resolvedOutput,
                    resultPort = resultPort,
                    incremental = incremental,
                    enableProfile = enableProfile,
                    enablePhaseProfile = enablePhaseProfile,
                    includeUserDict = includeUserDict,
                    warmup = warmup,
                    runs = runs,
                )
            } catch (t: Throwable) {
                Log.e(TAG, "Benchmark failed", t)
                val trace = Log.getStackTraceString(t)
                if (resultPort > 0) {
                    runCatching {
                        val errJson = JSONObject().put("error", trace).toString()
                        Socket("127.0.0.1", resultPort).use { s ->
                            s.getOutputStream().write(errJson.toByteArray(StandardCharsets.UTF_8))
                            s.getOutputStream().flush()
                        }
                    }
                }
                if (resolvedOutput != null) {
                    runCatching {
                        val errFile = File("${resolvedOutput.absolutePath}.error")
                        errFile.parentFile?.mkdirs()
                        errFile.writeText(trace, StandardCharsets.UTF_8)
                    }
                }
                runOnUiThread { statusView.text = "ERROR: ${t.message}" }
            } finally {
                executor.shutdown()
            }
        }
    }

    private fun updateStatus(msg: String) {
        Log.i(TAG, msg)
        runOnUiThread { statusView.text = msg }
    }

    private fun loadItems(file: File): List<BenchItem> {
        val items = ArrayList<BenchItem>()
        BufferedReader(InputStreamReader(FileInputStream(file), StandardCharsets.UTF_8)).use { br ->
            while (true) {
                val line = br.readLine() ?: break
                if (line.isBlank()) continue
                val obj = JSONObject(line)
                items.add(
                    BenchItem(
                        id = obj.getString("id"),
                        left = obj.optString("left", ""),
                        reading = obj.getString("reading"),
                    )
                )
            }
        }
        return items
    }

    private fun runBenchmark(
        mode: String,
        inputFile: File,
        packDir: File?,
        outputFile: File?,
        resultPort: Int,
        incremental: Boolean,
        enableProfile: Boolean,
        enablePhaseProfile: Boolean,
        includeUserDict: Boolean,
        warmup: Int,
        runs: Int,
    ) {
        updateStatus("Loading items from ${inputFile.name}...")
        val items = loadItems(inputFile)
        require(items.isNotEmpty()) { "Input file contains no benchmark items: $inputFile" }
        updateStatus("Loaded ${items.size} items. Initializing KanaKanjiEngine...")

        val tEngine0 = SystemClock.elapsedRealtime()
        val entryPoint = EntryPointAccessors.fromApplication(
            applicationContext,
            KanaKanjiEngineEntryPoint::class.java,
        )
        val engine = entryPoint.kanaKanjiEngine()
        val userDictRepo = if (includeUserDict) entryPoint.userDictionaryRepository() else null
        engine.buildSudachiDictionary(applicationContext)
        engine.buildNeologdDictionary(applicationContext)
        val engineLoadMs = SystemClock.elapsedRealtime() - tEngine0
        updateStatus(
            "Engine ready in ${engineLoadMs}ms " +
                "(sudachi=${engine.isSudachiDictionaryInitialized()}, " +
                "neologd=${engine.isNeologdDictionaryInitialized()}, " +
                "includeUserDict=$includeUserDict)"
        )

        var tables: JasmineConversionTables? = null
        var converter: JasmineConversionDraftConverter? = null
        var profiler: JasmineConversionProfiler? = null
        var phaseProfiler: JasmineConversionPhaseProfiler? = null
        var packLoadMs = 0L
        if (mode == "jasmine") {
            require(packDir != null && File(packDir, "meta.txt").isFile && File(packDir, "model.txt").isFile) {
                "Invalid pack_dir: $packDir"
            }
            updateStatus("Loading Pack v2 from ${packDir.absolutePath}...")
            val tPack0 = SystemClock.elapsedRealtime()
            val tbl = JasmineConversionTables(packDir)
            if (enableProfile) {
                profiler = JasmineConversionProfiler()
                tbl.profiler = profiler
            }
            val mdl = LightGbmModel(File(packDir, "model.txt"))
            val conv = JasmineConversionDraftConverter(tbl, mdl)
            if (enablePhaseProfile) {
                phaseProfiler = JasmineConversionPhaseProfiler()
                conv.phaseProfiler = phaseProfiler
            }
            packLoadMs = SystemClock.elapsedRealtime() - tPack0
            tables = tbl
            converter = conv
            updateStatus(
                "Pack loaded in ${packLoadMs}ms " +
                    "(V=${tbl.V}, vecs=${tbl.vecs}, dim=${tbl.dim}, " +
                    "profile=$enableProfile, phaseProfile=$enablePhaseProfile, ${tbl.madviseSummary})"
            )
        }

        val connTable = engine.connectionCostTable()

        fun convertPrefix(left: String, reading: String): Triple<String, Long, Long> {
            return runBlocking {
                if (mode == "base") {
                    val t0 = System.nanoTime()
                    val cands = engine.getDraftCandidatesLatticeOnly(
                        input = reading,
                        n = 1,
                        userDictionaryRepository = userDictRepo,
                        learnRepository = null,
                    )
                    val t1 = System.nanoTime()
                    val out = cands.firstOrNull()?.string ?: reading
                    Triple(out, t1 - t0, 0L)
                } else {
                    val conv = converter!!
                    val t0 = System.nanoTime()
                    val (lattice, _) = engine.getDraftLatticeWords(
                        input = reading,
                        userDictionaryRepository = userDictRepo,
                        learnRepository = null,
                    )
                    val words = ArrayList<JasmineConversionDraftConverter.Word>(lattice.size)
                    for (w in lattice) {
                        words.add(
                            JasmineConversionDraftConverter.Word(
                                w.start,
                                w.readingLength,
                                w.surface,
                                w.leftId.toInt(),
                                w.rightId.toInt(),
                                w.cost,
                            )
                        )
                    }
                    val t1 = System.nanoTime()
                    val out = conv.convert(left, reading, words, connTable::cost) ?: reading
                    val t2 = System.nanoTime()
                    Triple(out, t1 - t0, t2 - t1)
                }
            }
        }

        val totalSteps = if (incremental) items.sumOf { it.reading.length } else items.size
        require(totalSteps > 0) { "Total benchmark steps must be > 0" }

        for (w in 1..warmup) {
            updateStatus("Warmup $w/$warmup (${items.size} items, $totalSteps steps, mode=$mode, inc=$incremental)...")
            tables?.clearCaches()
            converter?.clearDecisionCache()
            for (item in items) {
                if (incremental) {
                    val len = item.reading.length
                    for (k in 1..len) {
                        convertPrefix(item.left, item.reading.substring(0, k))
                    }
                } else {
                    convertPrefix(item.left, item.reading)
                }
            }
        }

        val runSummaries = JSONArray()
        var firstRunOutputs: List<String>? = null
        var lastOutputs: List<String> = emptyList()
        var allRunsIdentical = true

        for (r in 1..runs) {
            tables?.clearCaches()
            converter?.clearDecisionCache()
            profiler?.reset()
            phaseProfiler?.reset()
            Runtime.getRuntime().gc()
            SystemClock.sleep(200)
            updateStatus(
                "Run $r/$runs (${items.size} items, $totalSteps steps, mode=$mode, " +
                    "inc=$incremental, profile=$enableProfile, phaseProfile=$enablePhaseProfile)..."
            )

            val totalNsArr = LongArray(totalSteps)
            val latticeNsArr = LongArray(totalSteps)
            val rerankNsArr = LongArray(totalSteps)
            val finalKeyNsArr = LongArray(items.size)
            val outs = ArrayList<String>(items.size)

            var stepIdx = 0
            val runWall0 = System.nanoTime()
            for (i in items.indices) {
                val item = items[i]
                if (incremental) {
                    val len = item.reading.length
                    var finalOut = item.reading
                    var finalNs = 0L
                    for (k in 1..len) {
                        val (out, latNs, rerNs) = convertPrefix(item.left, item.reading.substring(0, k))
                        latticeNsArr[stepIdx] = latNs
                        rerankNsArr[stepIdx] = rerNs
                        totalNsArr[stepIdx] = latNs + rerNs
                        if (k == len) {
                            finalOut = out
                            finalNs = latNs + rerNs
                        }
                        stepIdx++
                    }
                    outs.add(finalOut)
                    finalKeyNsArr[i] = finalNs
                } else {
                    val (out, latNs, rerNs) = convertPrefix(item.left, item.reading)
                    outs.add(out)
                    latticeNsArr[stepIdx] = latNs
                    rerankNsArr[stepIdx] = rerNs
                    totalNsArr[stepIdx] = latNs + rerNs
                    finalKeyNsArr[i] = latNs + rerNs
                    stepIdx++
                }
            }
            val runWallMs = (System.nanoTime() - runWall0) / 1_000_000.0

            val diffFromRun1 = if (firstRunOutputs == null) {
                firstRunOutputs = outs
                0
            } else {
                var diff = 0
                for (i in outs.indices) {
                    if (outs[i] != firstRunOutputs[i]) diff++
                }
                if (diff > 0) allRunsIdentical = false
                diff
            }
            lastOutputs = outs

            val totalMsSum = totalNsArr.sum() / 1_000_000.0
            val latMsSum = latticeNsArr.sum() / 1_000_000.0
            val rerMsSum = rerankNsArr.sum() / 1_000_000.0
            val sorted = totalNsArr.copyOf().apply { sort() }
            val p50Ms = sorted[sorted.size / 2] / 1_000_000.0
            val p95Ms = sorted[(sorted.size * 95) / 100] / 1_000_000.0
            val p99Ms = sorted[(sorted.size * 99) / 100] / 1_000_000.0
            val meanMs = totalMsSum / totalSteps

            val sortedFinal = finalKeyNsArr.copyOf().apply { sort() }
            val finalMeanMs = finalKeyNsArr.sum() / 1_000_000.0 / items.size
            val finalP50Ms = sortedFinal[sortedFinal.size / 2] / 1_000_000.0

            val kDrift = minOf(500, totalSteps / 2)
            var firstSum = 0L
            var lastSum = 0L
            for (d in 0 until kDrift) {
                firstSum += totalNsArr[d]
                lastSum += totalNsArr[totalSteps - kDrift + d]
            }
            val firstDriftMs = if (kDrift > 0) firstSum / 1_000_000.0 / kDrift else 0.0
            val lastDriftMs = if (kDrift > 0) lastSum / 1_000_000.0 / kDrift else 0.0

            val runItemsOut = JSONArray()
            for (i in items.indices) {
                runItemsOut.put(
                    JSONObject().apply {
                        put("id", items[i].id)
                        put("output", outs[i])
                    }
                )
            }

            val runObj = JSONObject().apply {
                put("run", r)
                put("n_items", items.size)
                put("n_steps", totalSteps)
                put("total_ms", totalMsSum)
                put("wall_ms", runWallMs)
                put("mean_ms", meanMs)
                put("p50_ms", p50Ms)
                put("p95_ms", p95Ms)
                put("p99_ms", p99Ms)
                put("final_key_mean_ms", finalMeanMs)
                put("final_key_p50_ms", finalP50Ms)
                put("lattice_mean_ms", latMsSum / totalSteps)
                put("rerank_mean_ms", rerMsSum / totalSteps)
                put("drift_first_k_ms", firstDriftMs)
                put("drift_last_k_ms", lastDriftMs)
                put("drift_ratio_last_over_first", if (firstDriftMs > 0.0) lastDriftMs / firstDriftMs else 1.0)
                put("output_diff_from_run1", diffFromRun1)
                put("items", runItemsOut)
                if (profiler != null) {
                    val rerNsSum = rerankNsArr.sum()
                    val profObj = JSONObject().apply {
                        put("vocab_id_ms", profiler.vocabIdNs / 1e6)
                        put("vocab_id_calls", profiler.vocabIdCalls)
                        put("uni_df_cwn1_ms", profiler.uniDfCwn1Ns / 1e6)
                        put("uni_df_cwn1_calls", profiler.uniDfCwn1Calls)
                        put("wng_ms", profiler.wngNs / 1e6)
                        put("wng_calls", profiler.wngCalls)
                        put("cwn_ms", profiler.cwnNs / 1e6)
                        put("cwn_calls", profiler.cwnCalls)
                        put("chr_ms", profiler.chrNs / 1e6)
                        put("chr_calls", profiler.chrCalls)
                        put("w2v_ms", profiler.w2vNs / 1e6)
                        put("w2v_calls", profiler.w2vCalls)
                        put("lgbm_ms", profiler.lgbmNs / 1e6)
                        put("lgbm_calls", profiler.lgbmCalls)
                        put("rerank_total_ms", rerNsSum / 1e6)
                        put("formatted", profiler.formatBreakdown(rerNsSum))
                    }
                    put("profiler", profObj)
                    Log.i(TAG, "Profiler Run $r:\n${profiler.formatBreakdown(rerNsSum)}")
                }
                if (phaseProfiler != null) {
                    val rerNsSum = rerankNsArr.sum()
                    val pObj = JSONObject().apply {
                        put("calls", phaseProfiler.calls)
                        put("dp_ms", phaseProfiler.dpNs / 1e6)
                        put("cands_ms", phaseProfiler.candsNs / 1e6)
                        put("feat_pre_ms", phaseProfiler.featPreNs / 1e6)
                        put("feat_near_ng_chr_ralt_ms", phaseProfiler.featNearLocalNgChrNs / 1e6)
                        put("feat_near_cwn_ms", phaseProfiler.featNearCwnNs / 1e6)
                        put("feat_near_ctype_ms", phaseProfiler.featNearCtypeNs / 1e6)
                        put("feat_near_w2v_ms", phaseProfiler.featNearW2vNs / 1e6)
                        put("feat_far_w2v_ms", phaseProfiler.featFarW2vNs / 1e6)
                        put("feat_far_other_ms", phaseProfiler.featFarOtherNs / 1e6)
                        put("lgbm_ms", phaseProfiler.lgbmNs / 1e6)
                        put("cand_total", phaseProfiler.actualCandTotal)
                        put("cand_l1_hit", phaseProfiler.actualCandL1Hit)
                        put("cand_l2_hit", phaseProfiler.actualCandL2Hit)
                        put("cand_lgbm_full", phaseProfiler.actualCandLgbmFull)
                        put("formatted", phaseProfiler.formatBreakdown(rerNsSum))
                    }
                    put("phase_profiler", pObj)
                    Log.i(TAG, "PhaseProfiler Run $r:\n${phaseProfiler.formatBreakdown(rerNsSum)}")
                }
            }
            runSummaries.put(runObj)
            updateStatus(
                String.format(
                    "Run %d/%d done: mean=%.3fms/key p50=%.3fms p95=%.3fms final_mean=%.3fms (lat=%.3f rer=%.3f) total=%.2fs diff=%d",
                    r, runs, meanMs, p50Ms, p95Ms, finalMeanMs,
                    latMsSum / totalSteps, rerMsSum / totalSteps, totalMsSum / 1000.0, diffFromRun1,
                )
            )
        }

        val itemsOut = JSONArray()
        for (i in items.indices) {
            itemsOut.put(
                JSONObject().apply {
                    put("id", items[i].id)
                    put("output", lastOutputs[i])
                }
            )
        }

        val root = JSONObject().apply {
            put("mode", mode)
            put("incremental", incremental)
            put("include_user_dict", includeUserDict)
            put("input_path", inputFile.absolutePath)
            put("pack_dir", packDir?.absolutePath ?: "")
            put("n", items.size)
            put("n_steps", totalSteps)
            put("warmup", warmup)
            put("runs_count", runs)
            put("engine_load_ms", engineLoadMs)
            put("pack_load_ms", packLoadMs)
            put("sudachi_loaded", engine.isSudachiDictionaryInitialized())
            put("neologd_loaded", engine.isNeologdDictionaryInitialized())
            put("all_runs_identical", allRunsIdentical)
            put("runs", runSummaries)
            put("items", itemsOut)
        }

        val jsonStr = root.toString()
        if (outputFile != null) {
            outputFile.parentFile?.mkdirs()
            val tmpFile = File("${outputFile.absolutePath}.tmp")
            tmpFile.writeText(jsonStr, StandardCharsets.UTF_8)
            if (outputFile.exists()) outputFile.delete()
            tmpFile.renameTo(outputFile)
            File("${outputFile.absolutePath}.done").writeText("OK\n", StandardCharsets.UTF_8)
        }
        if (resultPort > 0) {
            Socket("127.0.0.1", resultPort).use { s ->
                s.getOutputStream().write(jsonStr.toByteArray(StandardCharsets.UTF_8))
                s.getOutputStream().flush()
            }
        }

        tables?.clearCaches()
        converter?.clearDecisionCache()
        updateStatus("FINISHED (port=$resultPort)")
        runOnUiThread { finish() }
    }

    companion object {
        private const val TAG = "SpeedBench"
    }
}
