package slouch.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer
import kotlin.math.exp
import org.json.JSONObject

/** Describes a pose model. The defaults fit every SpinePose model; model.json can change them. */
class ModelInfo(
    val name: String = "SpinePose",
    val ids: KeypointIds = KeypointIds(),
    /** The first keypoints outline the body and are used to follow you between frames. */
    val bodyPoints: Int = 20,
    val mean: FloatArray = floatArrayOf(123.675f, 116.28f, 103.53f),
    val std: FloatArray = floatArrayOf(58.395f, 57.12f, 57.375f),
    val split: Double = 2.0,
) {
    companion object {
        fun parse(json: String): ModelInfo {
            val o = JSONObject(json)
            val k = o.optJSONObject("keypoints") ?: JSONObject()
            val d = ModelInfo()
            fun floats(key: String, default: FloatArray): FloatArray =
                o.optJSONArray(key)?.let { a ->
                    require(a.length() == 3) { "$key needs three numbers" }
                    FloatArray(3) { a.getDouble(it).toFloat() }
                } ?: default
            return ModelInfo(
                o.optString("name", d.name),
                KeypointIds(
                    k.optInt("nose", d.ids.nose), k.optInt("left_ear", d.ids.leftEar), k.optInt("right_ear", d.ids.rightEar),
                    k.optInt("left_shoulder", d.ids.leftShoulder), k.optInt("right_shoulder", d.ids.rightShoulder),
                    k.optInt("left_hip", d.ids.leftHip), k.optInt("right_hip", d.ids.rightHip),
                    k.optInt("C7", d.ids.c7), k.optInt("T3", d.ids.t3), k.optInt("T8", d.ids.t8),
                    k.optInt("L1", d.ids.l1), k.optInt("L3", d.ids.l3), k.optInt("L5", d.ids.l5), k.optInt("sacrum", d.ids.sacrum),
                ),
                o.optInt("body_points", d.bodyPoints), floats("mean", d.mean), floats("std", d.std),
                o.optDouble("split", d.split),
            )
        }
    }
}

private fun OrtSession.inputShape() = (inputInfo.values.first().info as TensorInfo).shape

/** An RTMPose-style model: picture crop in, one row of x scores and one row of y scores per keypoint out. */
class PoseNet(private val env: OrtEnvironment, path: String, val info: ModelInfo, options: OrtSession.SessionOptions) : AutoCloseable {
    private val session = env.createSession(path, options)
    private val inputName = session.inputNames.first()
    val width: Int
    val height: Int
    private val input: FloatArray

    init {
        try {
            val shape = session.inputShape()
            require(shape.size == 4 && shape[1] == 3L) { "The model must take a picture with 3 color channels" }
            // SpinePose exports may leave the size open
            height = if (shape[2] > 0) shape[2].toInt() else 256
            width = if (shape[3] > 0) shape[3].toInt() else 192
            input = FloatArray(3 * width * height)
        } catch (e: Exception) {
            session.close()
            throw e
        }
    }

    /** Runs once on an empty picture and complains if the output isn't what we need. */
    fun check() {
        val pose = run(Picture(8, 8, IntArray(64)), Box(0.0, 0.0, 8.0, 8.0))
        val needed = maxOf(info.ids.highest, info.bodyPoints - 1)
        require(pose.points.size > needed) { "The model has ${pose.points.size} points, but number $needed is needed" }
    }

    fun run(picture: Picture, box: Box): Pose {
        // widen the box by a quarter and to the model's shape, as SpinePose does
        var w = (box.x1 - box.x0) * 1.25
        var h = (box.y1 - box.y0) * 1.25
        val aspect = width.toDouble() / height
        if (w > h * aspect) h = w / aspect else w = h * aspect
        val left = (box.x0 + box.x1 - w) / 2
        val top = (box.y0 + box.y1 - h) / 2
        sample(picture, left, top, w / width, h / height, width, height, false, info.mean, info.std, input)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, height.toLong(), width.toLong())).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                require(result.size() == 2) { "The model must have two outputs, but has ${result.size()}" }
                val xs = result.get(0) as OnnxTensor
                val ys = result.get(1) as OnnxTensor
                val (points, columns) = xs.info.shape.let { it[1].toInt() to it[2].toInt() }
                val rows = ys.info.shape[2].toInt()
                require(columns == (width * info.split).toInt() && rows == (height * info.split).toInt()) {
                    "Unexpected output size $columns x $rows for a $width x $height model"
                }
                val x = FloatArray(points * columns).also { xs.floatBuffer.get(it) }
                val y = FloatArray(points * rows).also { ys.floatBuffer.get(it) }
                val confidence = DoubleArray(points)
                val found = List(points) { k ->
                    val bestX = best(x, k * columns, columns)
                    val bestY = best(y, k * rows, rows)
                    confidence[k] = (x[k * columns + bestX] + y[k * rows + bestY]) / 2.0
                    Point(left + bestX / info.split * w / width, top + bestY / info.split * h / height)
                }
                return Pose(found, confidence)
            }
        }
    }

    private fun best(values: FloatArray, from: Int, count: Int): Int {
        var best = 0
        for (i in 1 until count) if (values[from + i] > values[from + best]) best = i
        return best
    }

    override fun close() = session.close()
}

/** RF-DETR: finds the largest person in the picture. Accurate but slow, so it runs rarely. */
class PersonFinder(private val env: OrtEnvironment, path: String, options: OrtSession.SessionOptions) : AutoCloseable {
    private val session = env.createSession(path, options)
    private val inputName = session.inputNames.first()
    private val size = session.inputShape()[2].toInt().takeIf { it > 0 } ?: 384
    private val input = FloatArray(3 * size * size)
    private val mean = floatArrayOf(0.485f * 255, 0.456f * 255, 0.406f * 255)
    private val std = floatArrayOf(0.229f * 255, 0.224f * 255, 0.225f * 255)

    fun find(picture: Picture): Box? {
        val stepX = picture.width.toDouble() / size
        val stepY = picture.height.toDouble() / size
        sample(picture, stepX / 2 - 0.5, stepY / 2 - 0.5, stepX, stepY, size, size, true, mean, std, input)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, size.toLong(), size.toLong())).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                val boxes = result.get(0) as OnnxTensor
                val scores = result.get(1) as OnnxTensor
                val (count, classes) = scores.info.shape.let { it[1].toInt() to it[2].toInt() }
                val b = FloatArray(count * 4).also { boxes.floatBuffer.get(it) }
                val s = FloatArray(count * classes).also { scores.floatBuffer.get(it) }
                return (0 until count).filter { 1 / (1 + exp(-s[it * classes + PERSON])) > 0.3 }.map {
                    val x = b[it * 4] * picture.width.toDouble()
                    val y = b[it * 4 + 1] * picture.height.toDouble()
                    val w = b[it * 4 + 2] * picture.width / 2.0
                    val h = b[it * 4 + 3] * picture.height / 2.0
                    Box(x - w, y - h, x + w, y + h)
                }.maxByOrNull { it.area }
            }
        }
    }

    override fun close() = session.close()

    private companion object {
        const val PERSON = 1
    }
}

/** Follows one person: finds them once, then looks around their last pose. */
class PoseEngine(
    private val net: PoseNet, private val finder: PersonFinder,
    private val minConfidence: Double, private val recheckS: Double, private val searchS: Double,
) {
    private var box: Box? = null
    private var searched = Double.NEGATIVE_INFINITY
    var finderMs = 0.0
        private set
    var poseMs = 0.0
        private set

    fun next(t: Double, original: Picture): Pose? {
        val picture = brighten(original)
        val wait = if (box == null) searchS else recheckS
        if (t - searched >= wait) {
            finderMs = timed { box = finder.find(picture) }
            searched = t
        }
        val around = box ?: return null
        lateinit var pose: Pose
        poseMs = timed { pose = net.run(picture, around) }
        val ids = net.info.ids
        val seen = maxOf(pose.confidence[ids.c7], pose.confidence[ids.sacrum], maxOf(pose.confidence[ids.leftEar], pose.confidence[ids.rightEar]))
        if (seen < minConfidence) {
            box = null
            return null
        }
        val body = pose.points.take(net.info.bodyPoints)
        val x0 = body.minOf { it.x }
        val x1 = body.maxOf { it.x }
        val y0 = body.minOf { it.y }
        val y1 = body.maxOf { it.y }
        val growX = (x1 - x0) * 0.075
        val growY = (y1 - y0) * 0.075
        box = Box(x0 - growX, y0 - growY, x1 + growX, y1 + growY)
        return pose
    }

    private inline fun timed(work: () -> Unit): Double {
        val start = System.nanoTime()
        work()
        return (System.nanoTime() - start) / 1e6
    }
}
