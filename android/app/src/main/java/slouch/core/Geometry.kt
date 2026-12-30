package slouch.core

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/** A point in picture pixels, with y pointing down. */
data class Point(val x: Double, val y: Double)

/** Angle of the line lower -> upper from vertical, in degrees. forward is +1 facing right, -1 facing left. */
fun lean(lower: Point, upper: Point, forward: Int): Double =
    Math.toDegrees(atan2(forward * (upper.x - lower.x), lower.y - upper.y))

/** How far the line turns forward at middle. Positive when the back is rounded. */
fun bend(lower: Point, middle: Point, upper: Point, forward: Int): Double =
    (lean(middle, upper, forward) - lean(lower, middle, forward) + 180).mod(360.0) - 180

fun distance(a: Point, b: Point): Double = hypot(a.x - b.x, a.y - b.y)

/** 100 at full, 0 at zero, a straight line in between. */
fun ramp(value: Double, full: Double, zero: Double): Double =
    ((value - zero) / (full - zero)).coerceIn(0.0, 1.0) * 100

/** One Euro filter for one point, the same as the Python OneEuroFilter package. */
class Smoother(private val minCutoff: Double, private val beta: Double, private val maxGap: Double) {
    private class Axis(val minCutoff: Double, val beta: Double) {
        var value = 0.0
        var slope = 0.0
        var started = false

        fun alpha(cutoff: Double, dt: Double): Double {
            val tau = 1 / (2 * Math.PI * cutoff)
            return 1 / (1 + tau / dt)
        }

        fun next(x: Double, dt: Double): Double {
            if (!started) {
                started = true
                value = x
            } else {
                val a = alpha(1.0, dt)
                slope = a * ((x - value) / dt) + (1 - a) * slope
                val b = alpha(minCutoff + beta * abs(slope), dt)
                value = b * x + (1 - b) * value
            }
            return value
        }
    }

    private var x = Axis(minCutoff, beta)
    private var y = Axis(minCutoff, beta)
    private var last: Double? = null

    fun next(t: Double, p: Point): Point {
        val before = last
        if (before == null || t - before > maxGap) {
            x = Axis(minCutoff, beta)
            y = Axis(minCutoff, beta)
        }
        val dt = if (before == null) 1.0 else (t - before).coerceAtLeast(1e-6)
        last = t
        return Point(x.next(p.x, dt), y.next(p.y, dt))
    }
}
