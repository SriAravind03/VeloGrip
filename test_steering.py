import unittest
from unittest.mock import Mock, patch

from hand_steering import HandSteeringApp, KeyManager, parse_settings


class Controls(unittest.TestCase):
    def setUp(self):
        with patch("hand_steering.ensure_model_downloaded"), patch.object(HandSteeringApp,"_rebuild_landmarker"):
            self.app = HandSteeringApp(parse_settings(["--preview", "--camera", "2", "--keys", "wasd"]))
        self.app.landmarker = Mock()

    def test_preview(self):
        self.assertIsNone(self.app.keys.controller)
        self.assertEqual(self.app.cfg["camera_index"],2)
        self.app.update_steering(45)
        self.app.update_pedals(0.1,0.9)
        self.assertEqual(self.app.keys.held,{"d","w"})
        self.app.update_pedals(None,None)
        self.assertEqual(self.app.keys.held,{"d"})

    def test_releases_on_lost_camera(self):
        output = Mock()
        self.app.keys = KeyManager(output)
        self.app.keys.hold("w")
        self.app.keys.hold("w")
        cap = Mock()
        cap.read.return_value=(False,None)
        with patch("hand_steering.cv2.VideoCapture",return_value=cap), patch("hand_steering.cv2.destroyAllWindows"):
            with self.assertRaisesRegex(RuntimeError,"stream stopped"):
                self.app.run()
        output.press.assert_called_once_with("w")
        output.release.assert_called_once_with("w")
        cap.release.assert_called_once()
        self.app.landmarker.close.assert_called_once()

    def test_camera_unavailable(self):
        cap=Mock()
        cap.isOpened.return_value=False
        with patch("hand_steering.cv2.VideoCapture",return_value=cap), patch("hand_steering.cv2.destroyAllWindows"):
            with self.assertRaisesRegex(RuntimeError, "camera 2"):
                self.app.run()
        cap.release.assert_called_once()
        self.app.landmarker.close.assert_called_once()
