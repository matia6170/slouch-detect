package slouch.app

import android.Manifest
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.BatteryManager
import android.os.Bundle
import android.view.Gravity
import android.view.OrientationEventListener
import android.view.Surface
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import java.util.concurrent.Executor
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private lateinit var screen: Overlay
    private lateinit var settings: Settings
    private lateinit var analyzer: Analyzer
    private lateinit var tilt: OrientationEventListener
    private val worker = Executors.newSingleThreadExecutor()
    private var analysis: ImageAnalysis? = null
    private var running: Any? = null

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { allowed ->
        if (allowed) start() else screen.show(message("The app needs the camera. Allow it in Android's settings."))
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        settings = Settings(this)
        screen = Overlay(this)
        analyzer = Analyzer(this, settings) { shown -> screen.post { screen.show(shown) } }
        val button = Button(this).apply {
            text = "Settings"
            setOnClickListener { startActivity(Intent(this@MainActivity, SettingsActivity::class.java)) }
        }
        val size = FrameLayout.LayoutParams.WRAP_CONTENT
        setContentView(FrameLayout(this).apply {
            fitsSystemWindows = true
            addView(screen)
            addView(button, FrameLayout.LayoutParams(size, size, Gravity.TOP or Gravity.END))
        })
        tilt = object : OrientationEventListener(this) {
            override fun onOrientationChanged(degrees: Int) {
                if (degrees != ORIENTATION_UNKNOWN && settings["rotation"] == "auto") {
                    analysis?.targetRotation = when (degrees) {
                        in 45 until 135 -> Surface.ROTATION_270
                        in 135 until 225 -> Surface.ROTATION_180
                        in 225 until 315 -> Surface.ROTATION_90
                        else -> Surface.ROTATION_0
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        tilt.enable()
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) start()
        else if (running == null) askCamera.launch(Manifest.permission.CAMERA)
    }

    override fun onPause() {
        tilt.disable()
        super.onPause()
    }

    override fun onDestroy() {
        worker.execute { analyzer.close() }
        worker.shutdown()
        super.onDestroy()
    }

    /** Starts the camera and models, or restarts them if a setting or the model changed. */
    private fun start() {
        val wanted = settings.snapshot() to getSharedPreferences("models", MODE_PRIVATE).getInt("changes", 0)
        if (wanted == running) return
        running = wanted
        screen.show(message("Loading the models..."))
        worker.execute { analyzer.prepare() }
        val provider = ProcessCameraProvider.getInstance(this)
        provider.addListener({
            try {
                bind(provider.get(), worker)
            } catch (e: Exception) {
                running = null
                screen.show(message("The camera did not start: ${e.message}"))
            }
        }, mainExecutor)
    }

    private fun bind(cameras: ProcessCameraProvider, executor: Executor) {
        val front = settings["lens"] == "front"
        val (width, height) = settings["resolution"].split("x").map { it.toInt() }
        val builder = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST) // always the newest frame
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setOutputImageRotationEnabled(true)
            .setResolutionSelector(
                ResolutionSelector.Builder().setResolutionStrategy(
                    ResolutionStrategy(android.util.Size(width, height), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER),
                ).build(),
            )
            .setTargetRotation(
                when (settings["rotation"]) {
                    "90" -> Surface.ROTATION_90
                    "180" -> Surface.ROTATION_180
                    "270" -> Surface.ROTATION_270
                    else -> Surface.ROTATION_0
                },
            )
        limitFrameRate(this, builder, front, settings.number("camera_fps").toInt())
        val next = builder.build()
        next.setAnalyzer(executor) { image -> analyzer.analyze(image) }
        cameras.unbindAll()
        cameras.bindToLifecycle(this, if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA, next)
        analysis = next
    }
}

fun message(text: String) = Shown(null, 0, 0, null, text, android.graphics.Color.WHITE, emptyList())

/** Battery temperature in °C, the only one every phone reports. */
fun batteryTemperature(context: android.content.Context): Double =
    (context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        ?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0
