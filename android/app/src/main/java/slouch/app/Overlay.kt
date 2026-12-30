package slouch.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import slouch.core.Point
import slouch.core.State

class Shown(val picture: Bitmap?, val width: Int, val height: Int, val state: State?, val status: String, val color: Int, val details: List<String>)

/** Draws the latest analyzed picture with the points, the scores and the timings. */
class Overlay(context: Context) : View(context) {
    private val unit = resources.displayMetrics.density
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val place = RectF()
    private var shown: Shown? = null

    fun show(next: Shown) {
        shown = next
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(Color.BLACK)
        val now = shown ?: return
        if (now.width > 0) {
            val scale = minOf(width / now.width.toFloat(), height / now.height.toFloat())
            val left = (width - now.width * scale) / 2
            val top = (height - now.height * scale) / 2
            place.set(left, top, left + now.width * scale, top + now.height * scale)
            now.picture?.let { canvas.drawBitmap(it, null, place, paint) }
            now.state?.let { state ->
                line(canvas, state.points, listOf("ear", "shoulder", "hip"), Color.rgb(255, 200, 0), scale)
                line(canvas, state.points, listOf("C7", "T3", "T8", "L1", "L3", "L5", "sacrum"), Color.rgb(220, 120, 255), scale)
            }
        }
        var y = 34 * unit
        now.state?.let { state ->
            text(canvas, "Alignment ${state.alignment?.toInt() ?: "--"}", 28f, now.color, y)
            y += 34 * unit
            text(canvas, "Movement ${state.movement.toInt()}", 28f, Color.WHITE, y)
            y += 28 * unit
        }
        text(canvas, now.status, 18f, now.color, y)
        now.details.reversed().forEachIndexed { i, detail ->
            text(canvas, detail, 14f, Color.WHITE, height - (16 + 19 * i) * unit)
        }
        if (now.state?.slouching == true) {
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = 10 * unit
            paint.color = now.color
            canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), paint)
        }
    }

    private fun line(canvas: Canvas, points: Map<String, Point>, names: List<String>, color: Int, scale: Float) {
        val dots = names.mapNotNull { points[it] }.map { place.left + it.x.toFloat() * scale to place.top + it.y.toFloat() * scale }
        paint.style = Paint.Style.FILL
        paint.strokeWidth = 2.5f * unit
        paint.color = color
        dots.zipWithNext { (x0, y0), (x1, y1) -> canvas.drawLine(x0, y0, x1, y1, paint) }
        dots.forEach { (x, y) -> canvas.drawCircle(x, y, 4 * unit, paint) }
    }

    private fun text(canvas: Canvas, message: String, size: Float, color: Int, y: Float) {
        paint.style = Paint.Style.FILL
        paint.textSize = size * unit
        paint.color = color
        paint.setShadowLayer(3 * unit, 0f, 0f, Color.BLACK)
        canvas.drawText(message, 14 * unit, y, paint)
        paint.clearShadowLayer()
    }
}
