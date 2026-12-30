package slouch.core

import kotlin.math.abs

/** Raw model output for one person: a position and a confidence per keypoint. */
class Pose(val points: List<Point>, val confidence: DoubleArray)

/** Where each named point sits in the model's output. The defaults are SpinePose's. */
data class KeypointIds(
    val nose: Int = 0,
    val leftEar: Int = 3, val rightEar: Int = 4,
    val leftShoulder: Int = 5, val rightShoulder: Int = 6,
    val leftHip: Int = 11, val rightHip: Int = 12,
    val c7: Int = 18, val t3: Int = 30, val t8: Int = 29,
    val l1: Int = 28, val l3: Int = 27, val l5: Int = 26, val sacrum: Int = 19,
) {
    val highest get() = listOf(
        nose, leftEar, rightEar, leftShoulder, rightShoulder, leftHip, rightHip, c7, t3, t8, l1, l3, l5, sacrum,
    ).max()

    /** The points we use when the left or right side of the body faces the camera. */
    fun side(left: Boolean): Map<String, Int> = mapOf(
        "ear" to if (left) leftEar else rightEar,
        "shoulder" to if (left) leftShoulder else rightShoulder,
        "hip" to if (left) leftHip else rightHip,
        "C7" to c7, "T3" to t3, "T8" to t8, "L1" to l1, "L3" to l3, "L5" to l5, "sacrum" to sacrum,
    )
}

class State(
    val points: Map<String, Point>,
    val lowBack: Double?,
    val head: Double?,
    val alignment: Double?,
    /** What pulls the score down, or why there is none. */
    val problem: String,
    val movement: Double,
    val minutesStill: Double,
    val lowS: Double,
    val slouching: Boolean,
)

/** Which way you face, by majority over the last seconds, so single frames can't flip it. */
class Facing(private val seconds: Double) {
    private val votes = ArrayDeque<Pair<Double, Int>>()
    var forward: Int? = null
        private set

    fun update(t: Double, vote: Int): Int {
        votes.addLast(t to vote)
        while (t - votes.first().first > seconds) votes.removeFirst()
        val mean = votes.sumOf { it.second } / votes.size.toDouble()
        val current = forward
        if (current == null || mean * current < -0.5) forward = vote
        return forward!!
    }
}

/** Scores posture frame by frame from two angles. A port of slouch/monitor.py; keep the two the same. */
class Monitor(private val limits: Limits, private val ids: KeypointIds = KeypointIds()) {
    private val facing = Facing(maxOf(2.0, limits.smoothGapS))
    private val slouch = SlouchTimer(limits)
    private val movement = MovementTracker(limits)
    private var smoothers = emptyMap<String, Smoother>()
    private var forwardNow: Int? = null

    private class Result(val lowBack: Double?, val head: Double?, val alignment: Double?, val problem: String)

    private fun unknown(problem: String) = Result(null, null, null, problem)

    private fun findFacing(t: Double, pose: Pose): Int? {
        val c = pose.confidence
        if (minOf(c[ids.nose], maxOf(c[ids.leftEar], c[ids.rightEar])) < limits.minConfidence) return facing.forward
        val ears = (pose.points[ids.leftEar].x + pose.points[ids.rightEar].x) / 2
        return facing.update(t, if (pose.points[ids.nose].x > ears) 1 else -1)
    }

    private fun align(points: Map<String, Point>, forward: Int): Result {
        val ear = points["ear"]
        val c7 = points["C7"]
        val l1 = points["L1"]
        val sacrum = points["sacrum"]
        if (ear == null || c7 == null || l1 == null || sacrum == null) return unknown("can't see your ear and back clearly")
        val lowBack = bend(sacrum, l1, c7, forward)
        val head = lean(c7, ear, forward)
        val backScore = ramp(lowBack, limits.lowBackFull, limits.lowBackZero)
        val headScore = ramp(head, limits.headFull, limits.headZero)
        val worst = minOf(backScore, headScore)
        val problem = when {
            worst >= limits.slouchBelow -> ""
            backScore <= headScore -> "lower back is curled"
            else -> "head is far forward"
        }
        return Result(lowBack, head, worst, problem)
    }

    /** pose is null if nobody was found. */
    fun update(t: Double, pose: Pose?, width: Int, height: Int): State {
        var points = emptyMap<String, Point>()
        var result = unknown("nobody in view")
        var body: List<Point>? = null
        var torso = 1.0
        val forward = pose?.let { findFacing(t, it) }
        if (pose != null && forward == null) {
            result = unknown("can't see your face from the side")
        } else if (pose != null && forward != null) {
            val side = ids.side(left = forward < 0)
            if (forward != forwardNow) {
                forwardNow = forward
                smoothers = side.mapValues { Smoother(limits.smoothCutoffHz, limits.smoothBeta, limits.smoothGapS) }
            }
            points = side.filterValues { i ->
                val p = pose.points[i]
                pose.confidence[i] >= limits.minConfidence && p.x >= 0 && p.x < width && p.y >= 0 && p.y < height
            }.mapValues { (name, i) -> smoothers.getValue(name).next(t, pose.points[i]) }
            torso = distance(pose.points[side.getValue("shoulder")], pose.points[side.getValue("hip")])
            val shoulders = abs(pose.points[ids.leftShoulder].x - pose.points[ids.rightShoulder].x)
            result = if (shoulders <= limits.maxTurn * torso) align(points, forward)
            else unknown("not side-on: the camera must see you from the side")
            body = listOf("ear", "shoulder", "hip").map { points[it] }.takeIf { null !in it }?.filterNotNull()
        }
        slouch.update(t, result.alignment)
        movement.update(t, body, torso)
        return State(
            points, result.lowBack, result.head, result.alignment, result.problem,
            movement.score(t), movement.minutesSince(t), slouch.lowS, slouch.slouching,
        )
    }
}
