# Slouch for Android

Runs the whole thing on the phone, offline. The app has no internet permission. It needs a 64-bit phone with Android 8 or newer.

## Install

Every push that changes `android/` builds a new APK on GitHub. On the phone, sign in to GitHub, open the repository's **Releases** and tap `slouch.apk`. New versions install over the old one and keep your settings.

Close LensCast first, because only one app can use the camera. The app works while its screen is open, so keep the phone plugged in.

## Settings

Resolution, frame rates, engine, threads, score limits and alerts are all under **Settings** in the app and apply when you go back.

## Loading another model

**Settings > Load a model file** takes either:

- an `.onnx` file with the same keypoints as SpinePose, such as SpinePose small or large, or
- a `.zip` with `model.onnx` and a `model.json` that describes what is different.

The model is tried first, and the old one stays if it doesn't run. Everything in `model.json` is optional:

```json
{
  "name": "My model",
  "keypoints": {"nose": 0, "left_ear": 3, "right_ear": 4, "left_shoulder": 5, "right_shoulder": 6,
                "left_hip": 11, "right_hip": 12, "C7": 18, "T3": 30, "T8": 29, "L1": 28, "L3": 27, "L5": 26, "sacrum": 19},
  "body_points": 20,
  "mean": [123.675, 116.28, 103.53],
  "std": [58.395, 57.12, 57.375],
  "split": 2.0,
  "limits": {"low_back_full": 8, "low_back_zero": 23, "head_full": 11, "head_zero": 46}
}
```

It must be an RTMPose-style model (SimCC: one output for x, one for y) that includes the spine points. `limits` sets the matching values in Settings.

## Code

`slouch/core` holds the scoring and model code and has no Android parts. It is a port of `slouch/monitor.py` and `slouch/scoring.py`. After changing those, run `python android/make_test_data.py`; the app's tests then check that both still agree.

`debug.keystore` signs the builds so updates install cleanly. It is a throwaway key, not for publishing in a store.

The SpinePose weights inside the APK are by DFKI, licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only.
