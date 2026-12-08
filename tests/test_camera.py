"""Control-flow regressions; no OpenCV installation, camera or GUI required."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class CameraTests(unittest.TestCase):
    def device(self, opened=True, frame=(True, object()), key=ord('q')):
        cv = Mock()
        cap = cv.VideoCapture.return_value
        cap.isOpened.return_value = opened
        cap.read.return_value = frame
        net = cv.dnn_DetectionModel.return_value
        net.detect.return_value = ([], [], [])
        cv.waitKey.return_value = key
        return cv, cap, net

    def run_detector(self, cv):
        with contextlib.redirect_stdout(io.StringIO()):
            main.run_detection(cv)

    def assert_cleaned(self, cv, cap):
        cap.release.assert_called_once_with()
        cv.destroyAllWindows.assert_called_once_with()

    def test_closed_camera_never_reads_or_detects(self):
        cv, cap, net = self.device(opened=False)
        with self.assertRaisesRegex(RuntimeError, 'could not be opened'):
            self.run_detector(cv)
        cap.read.assert_not_called()
        net.detect.assert_not_called()
        self.assert_cleaned(cv, cap)

    def test_failed_or_empty_frame_never_reaches_detector(self):
        for frame in ((False, None), (False, object()), (True, None)):
            with self.subTest(frame=frame):
                cv, cap, net = self.device(frame=frame)
                with self.assertRaisesRegex(RuntimeError, 'Could not read a frame'):
                    self.run_detector(cv)
                net.detect.assert_not_called()
                cv.imshow.assert_not_called()
                self.assert_cleaned(cv, cap)

    def test_failed_read_after_success_does_not_reuse_previous_frame(self):
        cv, cap, net = self.device(key=-1)
        cap.read.side_effect = [(True, object()), (False, None)]
        with self.assertRaisesRegex(RuntimeError, 'Could not read a frame'):
            self.run_detector(cv)
        self.assertEqual(cap.read.call_count, 2)
        net.detect.assert_called_once()
        self.assert_cleaned(cv, cap)

    def test_q_and_escape_exit_after_one_frame(self):
        for key in (ord('q'), 27, 0x100 | ord('q')):
            with self.subTest(key=key):
                cv, cap, net = self.device(key=key)
                self.run_detector(cv)
                net.detect.assert_called_once()
                cap.read.assert_called_once()
                self.assert_cleaned(cv, cap)

    def test_inference_failure_still_releases_camera(self):
        cv, cap, net = self.device()
        net.detect.side_effect = ValueError('inference failed')
        with self.assertRaisesRegex(ValueError, 'inference failed'):
            self.run_detector(cv)
        self.assert_cleaned(cv, cap)

    def test_keyboard_interrupt_still_releases_camera(self):
        cv, cap, _ = self.device()
        cap.read.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_detector(cv)
        self.assert_cleaned(cv, cap)

    def test_asset_paths_do_not_depend_on_working_directory(self):
        cv, _, _ = self.device()
        self.run_detector(cv)
        weights, config = cv.dnn_DetectionModel.call_args.args
        self.assertEqual(Path(weights), Path(main.__file__).parent / 'frozen_inference_graph.pb')
        self.assertEqual(Path(config), Path(main.__file__).parent / 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt')

    def test_window_cleanup_runs_even_if_release_fails(self):
        cv, cap, _ = self.device()
        cap.release.side_effect = RuntimeError('release failed')
        with self.assertRaisesRegex(RuntimeError, 'release failed'):
            self.run_detector(cv)
        cv.destroyAllWindows.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
