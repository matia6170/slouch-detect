package slouch.app

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.net.Uri
import java.io.File
import java.io.InputStream
import java.util.zip.ZipInputStream
import org.json.JSONObject
import slouch.core.ModelInfo
import slouch.core.PersonFinder
import slouch.core.PoseNet

/** The model files on the phone: the ones that came with the app, and one you loaded yourself. */
class ModelStore(private val context: Context) {
    private val folder = File(context.filesDir, "models").apply { mkdirs() }
    private val custom = File(folder, "custom")
    private val env = OrtEnvironment.getEnvironment()

    val usesCustom get() = File(custom, MODEL).exists()

    private fun customInfo() = File(custom, INFO).let { if (it.exists()) ModelInfo.parse(it.readText()) else ModelInfo("your model") }

    fun name() = if (usesCustom) customInfo().name else "built in (SpinePose medium)"

    /** Models inside the app can't be opened directly, so they are copied out once per app version. */
    private fun builtIn(name: String): String {
        val version = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val file = File(folder, "$version-$name")
        if (!file.exists()) {
            folder.listFiles { f -> f.name.endsWith("-$name") }?.forEach { it.delete() }
            val partial = File(folder, "$name.partial")
            context.assets.open(name).use { input -> partial.outputStream().use { input.copyTo(it) } }
            check(partial.renameTo(file)) { "Could not store $name" }
        }
        return file.path
    }

    fun openPose(options: OrtSession.SessionOptions): PoseNet =
        if (usesCustom) PoseNet(env, File(custom, MODEL).path, customInfo(), options)
        else PoseNet(env, builtIn("pose.onnx"), ModelInfo(), options)

    fun openFinder(options: OrtSession.SessionOptions) = PersonFinder(env, builtIn("finder.onnx"), options)

    fun removeCustom() {
        custom.deleteRecursively()
    }

    /**
     * Loads a model from an .onnx file, or from a .zip holding model.onnx and optionally model.json.
     * The current model stays in use unless the new one runs. Returns the new model's name.
     */
    fun load(uri: Uri, settings: Settings): String {
        val fresh = File(folder, "new").apply { deleteRecursively(); mkdirs() }
        try {
            val stream = context.contentResolver.openInputStream(uri) ?: error("Could not open the file")
            stream.buffered().use { input ->
                input.mark(4)
                val zipped = input.read() == 'P'.code && input.read() == 'K'.code
                input.reset()
                if (zipped) unzip(input, fresh) else File(fresh, MODEL).outputStream().use { input.copyTo(it) }
            }
            require(File(fresh, MODEL).exists()) { "The zip has no $MODEL" }
            val json = File(fresh, INFO).takeIf { it.exists() }?.readText()
            val info = json?.let { ModelInfo.parse(it) } ?: ModelInfo("your model")
            OrtSession.SessionOptions().use { options -> PoseNet(env, File(fresh, MODEL).path, info, options).use { it.check() } }
            json?.let { JSONObject(it).optJSONObject("limits") }?.let { limits ->
                settings.applyLimits(limits.keys().asSequence().associateWith { limits.getDouble(it) })
            }
            custom.deleteRecursively()
            check(fresh.renameTo(custom)) { "Could not store the model" }
            return info.name
        } finally {
            fresh.deleteRecursively()
        }
    }

    private fun unzip(input: InputStream, into: File) {
        val zip = ZipInputStream(input)
        generateSequence { zip.nextEntry }.forEach { entry ->
            // only these two names are written, so a zip can't place files elsewhere
            val name = entry.name.substringAfterLast('/')
            if (name == MODEL || name == INFO) File(into, name).outputStream().use { zip.copyTo(it) }
        }
    }

    private companion object {
        const val MODEL = "model.onnx"
        const val INFO = "model.json"
    }
}
