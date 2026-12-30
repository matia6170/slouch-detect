package slouch.core

/** Every number the score depends on. The defaults match config.example.toml. */
data class Limits(
    val lowBackFull: Double = 8.0,
    val lowBackZero: Double = 23.0,
    val headFull: Double = 11.0,
    val headZero: Double = 46.0,
    val maxTurn: Double = 0.55,
    val slouchBelow: Double = 60.0,
    val slouchAfterS: Double = 120.0,
    val recoverS: Double = 5.0,
    val awayS: Double = 30.0,
    val moveFullMin: Double = 20.0,
    val moveZeroMin: Double = 60.0,
    val moveChange: Double = 0.15,
    val moveHoldS: Double = 5.0,
    val minConfidence: Double = 0.5,
    val smoothCutoffHz: Double = 1.0,
    val smoothBeta: Double = 0.0,
    /** Longer gaps between frames restart the smoothing. */
    val smoothGapS: Double = 0.5,
    /** Longer gaps between frames are not counted as slouching time. */
    val countGapS: Double = 1.0,
) {
    /** Low frame rates have long gaps by design, so the gap limits must grow with them. */
    fun forFrameRate(fps: Double): Limits =
        copy(smoothGapS = maxOf(smoothGapS, 3 / fps), countGapS = maxOf(countGapS, 3 / fps))
}

/** Slouching = the score stays low for long enough. Short rises don't reset it. */
class SlouchTimer(private val limits: Limits) {
    private var last: Double? = null
    private var goodS = 0.0
    var lowS = 0.0
        private set
    val slouching get() = lowS >= limits.slouchAfterS

    private fun reset() {
        lowS = 0.0
        goodS = 0.0
    }

    /** score is null while you cannot be measured; that time is not counted. */
    fun update(t: Double, score: Double?) {
        val before = last
        if (score == null) {
            if (before != null && t - before > limits.awayS) reset()
            return
        }
        var step = if (before == null) 0.0 else t - before
        if (step > limits.awayS) reset()
        if (step > limits.countGapS) step = 0.0
        last = t
        if (score < limits.slouchBelow) {
            lowS += step
            goodS = 0.0
        } else {
            goodS += step
            if (goodS >= limits.recoverS) reset()
        }
    }
}

/** Remembers when you last settled into a clearly different position, or left the chair. */
class MovementTracker(private val limits: Limits) {
    private val window = ArrayDeque<Pair<Double, List<Point>>>()
    private var reference: List<Point>? = null
    private var lastSeen: Double? = null
    private var changed: Double? = null

    fun update(t: Double, position: List<Point>?, torso: Double) {
        if (changed == null) changed = t
        if (position == null) return
        lastSeen?.let {
            if (t - it > limits.awayS) {
                window.clear()
                reference = null
                changed = t
            }
        }
        lastSeen = t
        window.addLast(t to position)
        if (t - window.first().first < limits.moveHoldS) return
        while (t - window.first().first > limits.moveHoldS) window.removeFirst()
        val settled = position.indices.map { i ->
            Point(median(window.map { it.second[i].x }), median(window.map { it.second[i].y }))
        }
        val old = reference
        if (old == null) {
            reference = settled
        } else if (settled.indices.maxOf { distance(settled[it], old[it]) } > limits.moveChange * torso) {
            reference = settled
            changed = t
        }
    }

    fun minutesSince(t: Double): Double = changed?.let { (t - it) / 60 } ?: 0.0

    fun score(t: Double): Double = ramp(minutesSince(t), limits.moveFullMin, limits.moveZeroMin)

    private fun median(values: List<Double>): Double {
        val sorted = values.sorted()
        val middle = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[middle] else (sorted[middle - 1] + sorted[middle]) / 2
    }
}
