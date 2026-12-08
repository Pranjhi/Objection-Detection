# Camera object detection

OpenCV camera demo using the existing MobileNet SSD model and COCO labels in this repository. This change retains the original detection settings and bundled model files.

## Run

Use Python 3 and a GUI-capable installation of OpenCV:

```sh
python3 -m pip install opencv-python
python3 main.py
```

Allow the operating system to access your webcam. Camera index `0` is used. Keep the **Output** window focused and press **q** or **Escape** to exit; **Ctrl+C** also releases the camera. Failed camera opening or frame reads stop with a clear error instead of sending an empty image into detection. The camera and OpenCV windows are cleaned up when detection or display raises an exception.

Model and label paths resolve relative to `main.py`, so launching it from another working directory is supported. Importing `main` does not open a camera or load OpenCV.

## Regression checks

```sh
python3 -m unittest discover -s tests -v
```

These eight tests use camera, detector and GUI test doubles; they do not activate a webcam. They check failed opening, invalid reads (including failure after a valid frame), quit keys, interruption/inference cleanup, path resolution and window cleanup after a release error. CI runs the same checks without OpenCV or model inference.

Live camera capture, operating-system permissions, GUI behavior and the bundled model's compatibility with a particular OpenCV installation still require testing on the target device. No hardware/inference validation is claimed by the automated tests.
