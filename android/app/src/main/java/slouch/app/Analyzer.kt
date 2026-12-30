package slouch.app

import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Color
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import androidx.camera.core.ImageProxy
import java.io.File
import java.io.PrintWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import slouch.core.Monitor
import slouch.core.Picture
import slouch.core.PersonFinder
import slouch.core.PoseEngine
import slouch.core.PoseNet
import slouch.core.State

/** Turns camera frames into scores, drawings, alerts and a log. Everything here runs on one worker thread. */
class Analyzer(private val context: Context, private val settings: Settings, private val show: (Shown) -> Unit) {
    private val store = ModelStore(context)
    private var net: PoseNet? = null
    private var finder: PersonFinder? = null
    private var engine: PoseEngine? = null
    private var monitor: Monitor? = null
    private var log: PrintWriter? = null
    private var note = ""
    private var wantedFps = 4.0
    private var lastFrame = 0.0
    private var lastAlert = Double.NEGATIVE_INFINITY
    private var lastLog = Double.NEGATIVE_INFINITY
    private var lastBattery = Double.NEGATIVE_INFINITY
    private var temperature = 0.0
    private val finished = ArrayDeque<Double>()
    private val poseTimes = ArrayDeque<Double>()

    private fun now() = SystemClock.elapsedRealtime() / 1000.0

    private fun options(accelerator: String): OrtSession.SessionOptions {
        val threads = settings.number("threads").toInt()
        return OrtSession.SessionOptions().apply {
            when (accelerator) {
                "xnnpack" -> {
                    setIntraOpNumThreads(1) // XNNPACK has its own threads
                    addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
                "nnapi" -> {
                    setIntraOpNumThreads(threads)
                    addNnapi()
                }
                else -> setIntraOpNumThreads(threads)
            }
        }
    }

    /** Opens the models with the current settings. */
    fun prepare() {
        close()
        note = ""
        try {
            val wanted = settings["engine"]
            net = try {
                options(wanted).use { store.openPose(it) }.also { it.check() }
            } catch (e: Exception) {
                if (wanted == "cpu") throw e
                note = "$wanted failed, using the CPU: ${e.message?.take(60)}"
                options("cpu").use { store.openPose(it) }
            }
            finder = options("cpu").use { store.openFinder(it) }
            wantedFps = settings.number("fps")
            engine = PoseEngine(net!!, finder!!, settings.number("min_confidence"), settings.number("recheck_s"), settings.number("search_s"))
            // when hot it runs at 1 per second, so gaps of that length must be accepted too
            monitor = Monitor(settings.limits(minOf(wantedFps, 1.0)).let { slow ->
                val normal = settings.limits(wantedFps)
                slow.copy(smoothGapS = normal.smoothGapS)
            }, net!!.info.ids)
            log = openLog()
        } catch (e: Exception) {
            close()
            show(message("The models did not load: ${e.message}"))
        }
    }

    fun analyze(image: ImageProxy) {
        image.use {
            val t = now()
            val current = engine ?: return
            if (t - lastBattery > 5) {
                temperature = batteryTemperature(context)
                lastBattery = t
            }
            val hot = temperature > settings.number("hot_c")
            val fps = if (hot) minOf(wantedFps, 1.0) else wantedFps
            // a little early is fine; otherwise a 15 fps camera could never give exactly 4 per second
            if (t - lastFrame < 0.9 / fps) return
            lastFrame = t
            try {
                val bitmap = it.toBitmap()
                val pixels = IntArray(bitmap.width * bitmap.height)
                bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                val picture = Picture(bitmap.width, bitmap.height, pixels)
                val state = monitor!!.update(t, current.next(t, picture), picture.width, picture.height)
                finished.addLast(now())
                poseTimes.addLast(current.poseMs)
                if (finished.size > 20) finished.removeFirst()
                if (poseTimes.size > 20) poseTimes.removeFirst()
                val (status, color) = describe(state)
                show(Shown(bitmap.takeIf { settings.on("show_picture") }, picture.width, picture.height, state, status, color, details(picture, state, hot)))
                if (state.slouching) alert(t)
                if (t - lastLog >= 1) {
                    lastLog = t
                    write(state)
                }
            } catch (e: Exception) {
                show(message("Analysis failed: ${e.message}"))
            }
        }
    }

    private fun clock(seconds: Double) = "%d:%02d".format(seconds.toInt() / 60, seconds.toInt() % 60)

    private fun describe(state: State): Pair<String, Int> = when {
        state.slouching -> "SLOUCHING for ${clock(state.lowS)}" + (if (state.problem.isEmpty()) "" else ": ${state.problem}") to Color.rgb(255, 80, 80)
        state.alignment == null -> state.problem to Color.LTGRAY
        state.problem.isNotEmpty() || state.lowS > 0 ->
            listOf(state.problem, "low for ${clock(state.lowS)} of ${clock(settings.number("slouch_after_s"))}")
                .filter { it.isNotEmpty() }.joinToString(", ") to Color.rgb(255, 170, 60)
        else -> "good" to Color.rgb(90, 220, 90)
    }

    private fun details(picture: Picture, state: State, hot: Boolean): List<String> {
        val span = finished.last() - finished.first()
        val rate = if (span > 0) (finished.size - 1) / span else 0.0
        return listOfNotNull(
            note.ifEmpty { null },
            state.lowBack?.let { "lower back %.0f°   head %.0f°   last moved %.0f min ago".format(it, state.head, state.minutesStill) },
            "pose %.0f ms   finder %.0f ms   %.1f per second".format(poseTimes.average(), engine!!.finderMs, rate),
            "%dx%d   battery %.0f °C%s".format(picture.width, picture.height, temperature, if (hot) ", slowed down" else ""),
        )
    }

    private fun alert(t: Double) {
        if (t - lastAlert < settings.number("repeat_s")) return
        lastAlert = t
        if (settings.on("vibrate")) {
            context.getSystemService(Vibrator::class.java)?.vibrate(VibrationEffect.createOneShot(500, VibrationEffect.DEFAULT_AMPLITUDE))
        }
        if (settings.on("beep")) {
            val tone = ToneGenerator(AudioManager.STREAM_MUSIC, 80)
            tone.startTone(ToneGenerator.TONE_PROP_BEEP2, 300)
            Thread { Thread.sleep(500); tone.release() }.start()
        }
    }

    /** Scores only, one line per second, in Android/data/slouch.app/files/logs. */
    private fun openLog(): PrintWriter? {
        val folder = File(context.getExternalFilesDir(null) ?: return null, "logs").apply { mkdirs() }
        val name = SimpleDateFormat("yyyy-MM-dd_HHmmss", Locale.US).format(Date())
        return PrintWriter(File(folder, "$name.csv")).apply { println("time,low_back,head,alignment,movement,low_seconds,slouching,pose_ms,battery_c") }
    }

    private fun write(s: State) {
        fun f(v: Double?) = v?.let { String.format(Locale.US, "%.1f", it) } ?: ""
        val time = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())
        log?.println(listOf(time, f(s.lowBack), f(s.head), f(s.alignment), f(s.movement), f(s.lowS), if (s.slouching) 1 else 0, f(engine?.poseMs), f(temperature)).joinToString(","))
        log?.flush()
    }

    fun close() {
        engine = null
        net?.close()
        finder?.close()
        log?.close()
        net = null
        finder = null
        log = null
        finished.clear()
        poseTimes.clear()
    }
}
