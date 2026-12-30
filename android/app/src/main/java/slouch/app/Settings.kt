package slouch.app

import android.content.Context
import slouch.core.Limits

/** One line on the settings screen. Everything is stored as text under its key. */
sealed class Setting(val key: String, val title: String, val help: String, val default: String)
class Heading(title: String) : Setting("", title, "", "")
class Choice(key: String, title: String, help: String, default: String, val options: List<Pair<String, String>>) :
    Setting(key, title, help, default)
class Number(key: String, title: String, help: String, default: Double, val min: Double, val max: Double) :
    Setting(key, title, help, default.toString().removeSuffix(".0"))
class Toggle(key: String, title: String, help: String, default: Boolean) : Setting(key, title, help, default.toString())

private fun same(vararg values: String) = values.map { it to it }
private val L = Limits()

/** The settings screen is built from this list. To add a setting, add a line here and read it below. */
val SETTINGS: List<Setting> = listOf(
    Heading("Camera"),
    Choice("lens", "Camera", "", "back", listOf("back" to "Back", "front" to "Front")),
    Choice("resolution", "Resolution", "The phone uses the closest size it has. The model works on a small crop, so 640x480 is usually enough.",
        "640x480", same("320x240", "640x480", "960x720", "1280x720", "1920x1080")),
    Choice("camera_fps", "Camera frame rate", "Lower keeps the phone cooler. It must be at least the analysis rate.", "15",
        listOf("0" to "Automatic") + same("10", "15", "24", "30")),
    Choice("rotation", "Picture rotation", "Automatic follows how the phone is held.", "auto",
        listOf("auto" to "Automatic", "0" to "Upright", "90" to "On its left side", "180" to "Upside down", "270" to "On its right side")),
    Toggle("show_picture", "Show the picture", "Turn off to save power once the camera is aimed.", true),

    Heading("Speed"),
    Number("fps", "Analyses per second", "2 to 4 is plenty for slouching.", 4.0, 0.2, 30.0),
    Choice("engine", "Run the model on", "CPU is the safest. Try the others and compare the pose time.", "cpu",
        listOf("cpu" to "CPU", "xnnpack" to "CPU with XNNPACK", "nnapi" to "NNAPI (GPU or DSP)")),
    Number("threads", "CPU threads", "The S8 has 4 fast cores.", 4.0, 1.0, 8.0),
    Number("recheck_s", "Look for the person again every (s)", "Slow, but it corrects mistakes in following you.", 60.0, 5.0, 3600.0),
    Number("search_s", "When nobody is found, look again after (s)", "", 3.0, 1.0, 600.0),
    Number("hot_c", "Slow down above battery temperature (°C)", "Drops to one analysis per second until it cools.", 42.0, 30.0, 60.0),

    Heading("Score: lower back bend"),
    Number("low_back_full", "100 points at (°)", "", L.lowBackFull, -45.0, 90.0),
    Number("low_back_zero", "0 points at (°)", "", L.lowBackZero, -45.0, 90.0),
    Heading("Score: head forward"),
    Number("head_full", "100 points at (°)", "", L.headFull, -45.0, 90.0),
    Number("head_zero", "0 points at (°)", "", L.headZero, -45.0, 90.0),

    Heading("Slouching"),
    Number("slouch_below", "Score counts as low below", "", L.slouchBelow, 1.0, 100.0),
    Number("slouch_after_s", "Slouching after low for (s)", "", L.slouchAfterS, 1.0, 3600.0),
    Number("recover_s", "Reset after sitting well for (s)", "", L.recoverS, 0.0, 600.0),
    Number("away_s", "You left after not being seen for (s)", "", L.awayS, 5.0, 3600.0),

    Heading("Movement"),
    Number("move_full_min", "100 points if you moved within (min)", "", L.moveFullMin, 0.0, 600.0),
    Number("move_zero_min", "0 points after (min)", "", L.moveZeroMin, 1.0, 600.0),
    Number("move_change", "Counts as moving (torso lengths)", "", L.moveChange, 0.01, 2.0),
    Number("move_hold_s", "New position must last (s)", "", L.moveHoldS, 1.0, 120.0),

    Heading("Alert when slouching"),
    Toggle("beep", "Beep", "", true),
    Toggle("vibrate", "Vibrate", "", true),
    Number("repeat_s", "Repeat every (s)", "", 60.0, 5.0, 3600.0),

    Heading("Detection"),
    Number("min_confidence", "Lowest point confidence", "Lower keeps going in poor light, but with worse points.", L.minConfidence, 0.05, 1.0),
    Number("max_turn", "How far from side-on is allowed", "Shoulder width divided by torso length.", L.maxTurn, 0.1, 2.0),
    Number("smooth_hz", "Smoothing cutoff (Hz)", "Lower is smoother but slower to react.", L.smoothCutoffHz, 0.05, 20.0),
    Number("smooth_beta", "Smoothing speed boost", "", L.smoothBeta, 0.0, 10.0),
)

class Settings(context: Context) {
    private val store = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val byKey = SETTINGS.associateBy { it.key }

    operator fun get(key: String): String = store.getString(key, null) ?: byKey.getValue(key).default
    operator fun set(key: String, value: String) = store.edit().putString(key, value).apply()
    fun number(key: String): Double = get(key).toDouble()
    fun on(key: String): Boolean = get(key) == "true"
    fun reset() = store.edit().clear().apply()

    /** Changes whenever any setting does. */
    fun snapshot(): Map<String, String> = SETTINGS.filter { it.key.isNotEmpty() }.associate { it.key to get(it.key) }

    /** Sets the score limits that come with a model. Unknown names and values out of range are refused. */
    fun applyLimits(limits: Map<String, Double>) {
        for ((key, value) in limits) {
            val setting = byKey[key] as? Number ?: throw IllegalArgumentException("Unknown setting \"$key\" in model.json")
            require(value in setting.min..setting.max) { "$key = $value in model.json is out of range" }
        }
        for ((key, value) in limits) set(key, value.toString().removeSuffix(".0"))
    }

    fun limits(fps: Double) = Limits(
        number("low_back_full"), number("low_back_zero"), number("head_full"), number("head_zero"), number("max_turn"),
        number("slouch_below"), number("slouch_after_s"), number("recover_s"), number("away_s"),
        number("move_full_min"), number("move_zero_min"), number("move_change"), number("move_hold_s"),
        number("min_confidence"), number("smooth_hz"), number("smooth_beta"),
    ).forFrameRate(fps)
}
