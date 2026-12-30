package slouch.core

import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.roundToInt

/** An upright picture as 0xAARRGGBB pixels. */
class Picture(val width: Int, val height: Int, val pixels: IntArray)

class Box(val x0: Double, val y0: Double, val x1: Double, val y1: Double) {
    val area get() = (x1 - x0) * (y1 - y0)
}

/** Lifts dark pictures to normal brightness. A port of brighten() in slouch/pose.py. */
fun brighten(picture: Picture): Picture {
    val counts = IntArray(256)
    var sum = 0L
    for (p in picture.pixels) for (shift in 0..16 step 8) {
        val v = p shr shift and 255
        counts[v]++
        sum += v
    }
    val total = picture.pixels.size * 3L
    var seen = 0L
    val bright = counts.indices.first { seen += counts[it]; seen > total * 0.9 }
    val level = (bright + sum.toDouble() / total) / 2
    if (level >= 70) return picture
    val gain = minOf(110 / maxOf(level, 1.0), 12.0)
    // strong gain also lifts the sensor noise
    val source = if (gain > 4) blur(picture, 1.2) else picture
    val lifted = IntArray(256) { (it * gain).roundToInt().coerceAtMost(255) }
    return Picture(picture.width, picture.height, IntArray(source.pixels.size) {
        val p = source.pixels[it]
        (lifted[p shr 16 and 255] shl 16) or (lifted[p shr 8 and 255] shl 8) or lifted[p and 255]
    })
}

private fun blur(picture: Picture, sigma: Double): Picture {
    val radius = 4
    val raw = DoubleArray(2 * radius + 1) { exp(-(it - radius) * (it - radius) / (2 * sigma * sigma)) }
    val kernel = FloatArray(raw.size) { (raw[it] / raw.sum()).toFloat() }
    fun pass(from: IntArray, step: Int, length: Int, position: (Int) -> Int) = IntArray(from.size) { i ->
        val at = position(i)
        var r = 0.5f
        var g = 0.5f
        var b = 0.5f
        for (k in -radius..radius) {
            val p = from[i + ((at + k).coerceIn(0, length - 1) - at) * step]
            val w = kernel[k + radius]
            r += w * (p shr 16 and 255)
            g += w * (p shr 8 and 255)
            b += w * (p and 255)
        }
        (r.toInt() shl 16) or (g.toInt() shl 8) or b.toInt()
    }
    val w = picture.width
    val across = pass(picture.pixels, 1, w) { it % w }
    return Picture(w, picture.height, pass(across, w, picture.height) { it / w })
}

/**
 * Samples the picture into planes for a model: output pixel (x, y) comes from (left + x * step, top + y * step).
 * Channels come out in blue, green, red order, because that is how the PC version feeds these models.
 */
fun sample(
    picture: Picture, left: Double, top: Double, stepX: Double, stepY: Double, outWidth: Int, outHeight: Int,
    clampEdges: Boolean, mean: FloatArray, std: FloatArray, out: FloatArray,
) {
    val plane = outWidth * outHeight
    val w = picture.width
    val h = picture.height
    for (y in 0 until outHeight) {
        val sy = top + y * stepY
        val y0 = floor(sy).toInt()
        val fy = (sy - y0).toFloat()
        for (x in 0 until outWidth) {
            val sx = left + x * stepX
            val x0 = floor(sx).toInt()
            val fx = (sx - x0).toFloat()
            var r = 0f
            var g = 0f
            var b = 0f
            for (j in 0..1) for (i in 0..1) {
                var px = x0 + i
                var py = y0 + j
                if (clampEdges) {
                    px = px.coerceIn(0, w - 1)
                    py = py.coerceIn(0, h - 1)
                } else if (px < 0 || py < 0 || px >= w || py >= h) {
                    continue // outside the picture is black
                }
                val weight = (if (i == 0) 1 - fx else fx) * (if (j == 0) 1 - fy else fy)
                val p = picture.pixels[py * w + px]
                r += weight * (p shr 16 and 255)
                g += weight * (p shr 8 and 255)
                b += weight * (p and 255)
            }
            val at = y * outWidth + x
            out[at] = (b - mean[0]) / std[0]
            out[at + plane] = (g - mean[1]) / std[1]
            out[at + 2 * plane] = (r - mean[2]) / std[2]
        }
    }
}
