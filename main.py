"""Run the camera detector. Importing this module never opens the camera."""
from pathlib import Path
import sys


def run_detection(cv2):
    """Detect objects until q/Escape, releasing the camera on every exit path."""
    root = Path(__file__).resolve().parent
    class_names = (root / 'coco.names').read_text().splitlines()
    net = cv2.dnn_DetectionModel(
        str(root / 'frozen_inference_graph.pb'),
        str(root / 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'),
    )
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)

    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera 0 could not be opened.')
        cap.set(3, 1280)
        cap.set(4, 720)
        cap.set(10, 70)

        while True:
            success, image = cap.read()
            if not success or image is None:
                raise RuntimeError('Could not read a frame from camera 0.')
            class_ids, confidences, boxes = net.detect(image, confThreshold=0.6)
            print(class_ids, boxes)
            if len(class_ids) != 0:
                for class_id, confidence, box in zip(
                    class_ids.flatten(), confidences.flatten(), boxes
                ):
                    cv2.rectangle(image, box, color=(0, 255, 0), thickness=2)
                    cv2.putText(
                        image, class_names[class_id - 1].upper(),
                        (box[0] + 5, box[1] + 15),
                        cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 1,
                    )
                    cv2.putText(
                        image, str(round(confidence * 100, 2)),
                        (box[0] + 200, box[1] + 30),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 0, 255), 1,
                    )
            cv2.imshow('Output', image)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    finally:
        try:
            cap.release()
        finally:
            cv2.destroyAllWindows()


def main():
    import cv2
    try:
        run_detection(cv2)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
