package slouch.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MonitorTest {
    private val rows = javaClass.getResource("/monitor.csv")!!.readText().trim().lines().map { it.trim().split(",") }

    /** The app must give the same answers as the PC version on the same poses. */
    @Test
    fun matchesThePcVersion() {
        val header = rows.first()
        val ids = header.filter { it.endsWith("_x") }.map { it.removeSuffix("_x").toInt() }
        val monitor = Monitor(Limits())
        val problems = mutableSetOf<String>()
        for (row in rows.drop(1)) {
            val cell = header.zip(row).toMap()
            val pose = if (cell.getValue("0_x").isEmpty()) null else {
                val points = MutableList(37) { Point(0.0, 0.0) }
                val confidence = DoubleArray(37)
                for (i in ids) {
                    points[i] = Point(cell.getValue("${i}_x").toDouble(), cell.getValue("${i}_y").toDouble())
                    confidence[i] = cell.getValue("${i}_c").toDouble()
                }
                Pose(points, confidence)
            }
            val t = cell.getValue("t")
            val state = monitor.update(t.toDouble(), pose, 960, 720)
            fun same(name: String, value: Double?) {
                val expected = cell.getValue(name).toDoubleOrNull()
                if (expected == null) assertEquals("$name at $t", null, value) else assertEquals("$name at $t", expected, value!!, 1e-3)
            }
            same("low_back", state.lowBack)
            same("head", state.head)
            same("alignment", state.alignment)
            same("movement", state.movement)
            same("minutes", state.minutesStill)
            same("low_s", state.lowS)
            assertEquals("problem at $t", cell.getValue("problem"), state.problem)
            assertEquals("slouching at $t", cell.getValue("slouching") == "1", state.slouching)
            problems += state.problem
        }
        assertTrue("the test data should cover every message: $problems", problems.size >= 6)
    }

    @Test
    fun slouchingIsAlsoNoticedAtOneFrameEveryTwoSeconds() {
        val timer = SlouchTimer(Limits().forFrameRate(0.5))
        for (i in 0..59) timer.update(i * 2.0, 20.0)
        assertFalse(timer.slouching)
        for (i in 60..61) timer.update(i * 2.0, 20.0)
        assertTrue(timer.slouching)
    }

    @Test
    fun darkPicturesAreBrightenedAndOthersAreNot() {
        val normal = Picture(20, 20, IntArray(400) { 0x787878 })
        assertTrue(brighten(normal) === normal)
        val dark = brighten(Picture(20, 20, IntArray(400) { 0x141414 }))
        assertEquals(110.0, (dark.pixels[210] and 255).toDouble(), 12.0)
    }

    @Test
    fun modelSettingsFillInDefaults() {
        val info = ModelInfo.parse("""{"name": "mine", "keypoints": {"C7": 40}, "mean": [0, 0, 0]}""")
        assertEquals("mine", info.name)
        assertEquals(40, info.ids.c7)
        assertEquals(19, info.ids.sacrum)
        assertEquals(0f, info.mean[1], 0f)
    }
}
