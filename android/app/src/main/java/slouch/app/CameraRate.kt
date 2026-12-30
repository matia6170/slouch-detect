package slouch.app

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.ImageAnalysis
import kotlin.math.abs

/** Asks the camera for the closest frame rate it offers. 0 leaves the choice to the phone. */
@OptIn(ExperimentalCamera2Interop::class)
fun limitFrameRate(context: Context, builder: ImageAnalysis.Builder, front: Boolean, fps: Int) {
    if (fps == 0) return
    val facing = if (front) CameraCharacteristics.LENS_FACING_FRONT else CameraCharacteristics.LENS_FACING_BACK
    val cameras = context.getSystemService(CameraManager::class.java) ?: return
    val range = cameras.cameraIdList.map { cameras.getCameraCharacteristics(it) }
        .firstOrNull { it.get(CameraCharacteristics.LENS_FACING) == facing }
        ?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
        ?.minByOrNull { abs(it.upper - fps) * 100 + abs(it.lower - fps) } ?: return
    Camera2Interop.Extender(builder).setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, range)
}
