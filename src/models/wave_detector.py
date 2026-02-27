import os
import sys
from typing import ClassVar, Final, List, Mapping, Optional, Sequence, Tuple, cast, Any

from typing_extensions import Self
from viam.media.video import ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import PointCloudObject, ResourceName
from viam.proto.service.vision import (Classification, Detection,
                                       GetPropertiesResponse)
from viam.components.camera import Camera
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.vision import *
from viam.utils import ValueTypes, struct_to_dict
from viam.media.utils.pil import viam_to_pil_image
import mediapipe as mp
import numpy as np
import logging
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class WaveDetector(Vision, EasyResource):
    # To enable debug-level logging, either run viam-server with the --debug option,
    # or configure your resource/machine to display debug logs.
    MODEL: ClassVar[Model] = Model(ModelFamily("viam", "hand-gesture"), "wave-detector")

    camera_client: Camera
    logger: logging.Logger
    recognizer: vision.GestureRecognizer  # type: ignore[type-arg]
    min_confidence: float

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        """This method creates a new instance of this Vision service.
        The default implementation sets the name from the `config` parameter.

        Args:
            config (ComponentConfig): The configuration for this resource
            dependencies (Mapping[ResourceName, ResourceBase]): The dependencies (both required and optional)

        Returns:
            Self: The resource
        """
        instance = super().new(config, dependencies)

        attrs = struct_to_dict(config.attributes)
        camera = str(attrs.get("camera", ""))
        if camera:
            cam = dependencies[Camera.get_resource_name(camera)]
            instance.camera_client = cast(Camera, cam)
        else:
            instance.logger.error(
                "must have camera configured"
            )
            raise RuntimeError(
                "must have camera configured"
            )

        # Resolve model path: use PyInstaller bundle root if running as a binary,
        # otherwise look next to this source file.
        if hasattr(sys, "_MEIPASS"):
            model_path = os.path.join(sys._MEIPASS, "gesture_recognizer.task")
        else:
            model_path = os.path.join(os.path.dirname(__file__), "gesture_recognizer.task")

        # Initialize the gesture recognizer model
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.GestureRecognizerOptions(base_options=base_options,
                                                running_mode=vision.RunningMode.IMAGE,
                                                num_hands=1,
                                                min_hand_detection_confidence=0.5,
                                                min_hand_presence_confidence=0.5,
                                                min_tracking_confidence=0.5
                                                )
        instance.recognizer = vision.GestureRecognizer.create_from_options(options)
        instance.min_confidence = float(attrs.get("min_confidence", 0.5))
        instance.logger.info(
            "WaveDetector initialized with camera=%s, min_confidence=%.2f",
            camera, instance.min_confidence
        )
        return instance

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:

        """This method allows you to validate the configuration object received from the machine,
        as well as to return any required dependencies or optional dependencies based on that `config`.

        Args:
            config (ComponentConfig): The configuration for this resource

        Returns:
            Tuple[Sequence[str], Sequence[str]]: A tuple where the
                first element is a list of required dependencies and the
                second element is a list of optional dependencies
        """
        attrs = struct_to_dict(config.attributes)
        camera: Any = attrs.get("camera", "")
        deps: List[str] = []


        if camera == "":
            raise ValueError("camera attribute is required")
        if not isinstance(camera, str):
            raise ValueError("camera attribute must be a string")
        deps.append(camera)

        min_confidence = attrs.get("min_confidence", 0.75)
        if not isinstance(min_confidence, (int, float)):
            raise ValueError("min_confidence must be a number")
        if not 0.0 <= float(min_confidence) <= 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0")

        return deps, []
    async def capture_all_from_camera(
        self,
        camera_name: str,
        return_image: bool = False,
        return_classifications: bool = False,
        return_detections: bool = False,
        return_object_point_clouds: bool = False,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> CaptureAllResult:
        self.logger.debug("capture_all_from_camera: fetching image")
        try:
            viam_imgs, _ = await self.camera_client.get_images()
            if not viam_imgs:
                raise ValueError("No images returned by get_images")
            viam_img = viam_imgs[0]
        except Exception as e:
            self.logger.error("Error getting image: %s", e)
            return CaptureAllResult()

        classifications = await self.get_classifications(viam_img, count=1, extra=extra, timeout=timeout)
        return CaptureAllResult(image=viam_img, classifications=classifications)

    async def get_detections_from_camera(
        self,
        camera_name: str,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> List[Detection]:
        self.logger.error("`get_detections_from_camera` is not implemented")
        raise NotImplementedError()

    async def get_detections(
        self,
        image: ViamImage,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> List[Detection]:
        self.logger.error("`get_detections` is not implemented")
        raise NotImplementedError()

    async def get_classifications_from_camera(
        self,
        camera_name: str,
        count: int,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> List[Classification]:
        self.logger.debug("Fetching image from camera")
        try:
            viam_imgs, _ = await self.camera_client.get_images()
            if not viam_imgs:
                raise ValueError("No images returned by get_images")
            viam_img = viam_imgs[0]
            self.logger.debug("Got image: mime_type=%s", viam_img.mime_type)
        except Exception as e:
            self.logger.error("Error getting image: %s", e)
            return []

        return await self.get_classifications(viam_img, count, extra=extra, timeout=timeout)

    async def get_classifications(
        self,
        image: ViamImage,
        count: int,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> List[Classification]:
        try:
            pil_img = viam_to_pil_image(image).convert("RGB")
            self.logger.debug("Converted to PIL: size=%s", pil_img.size)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(pil_img))
        except Exception as e:
            self.logger.error("Error converting image: %s", e)
            return []

        self.logger.debug("Running hand landmarker")
        result = self.recognizer.recognize(mp_image)  # type: ignore[attr-defined]

        if not result or not result.hand_world_landmarks:
            self.logger.debug("No hand detected")
            return []

        landmarks = result.hand_world_landmarks[0]
        open_palm_conf = self._open_palm_confidence(landmarks)
        pointing_down_conf = self._pointing_down_confidence(landmarks)
        self.logger.debug(
            "Open_Palm confidence: %.2f, Pointing_Down confidence: %.2f",
            open_palm_conf, pointing_down_conf
        )

        classifications = []
        if open_palm_conf >= self.min_confidence:
            classifications.append(Classification(class_name="Open_Palm", confidence=open_palm_conf))
        if pointing_down_conf >= self.min_confidence:
            classifications.append(Classification(class_name="Pointing_Down", confidence=pointing_down_conf))
        return classifications

    @staticmethod
    def _open_palm_confidence(world_landmarks: list) -> float:
        """Returns 0.0–1.0 based on how many fingers are extended.

        Uses 3D world-space distances so the result is robust to camera angle.
        A finger is extended when its tip is farther from the wrist than its
        proximal interphalangeal (PIP) joint.
        """
        wrist = world_landmarks[0]

        # Each tuple is (tip_idx, pip_idx) for index, middle, ring, pinky.
        # Landmark indices are fixed by the MediaPipe hand skeleton:
        #   index: tip=8, pip=6 | middle: tip=12, pip=10
        #   ring:  tip=16, pip=14 | pinky: tip=20, pip=18
        finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]

        def dist(a: object, b: object) -> float:
            # 3D Euclidean distance between two landmarks.
            # World landmarks are in metres, centred on the hand, so this is
            # angle-invariant — it doesn't matter which way the camera faces.
            return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) ** 0.5  # type: ignore[attr-defined]

        # A finger is "extended" when its tip is farther from the wrist than
        # its PIP (middle knuckle). When a finger curls into a fist the tip
        # folds back, shrinking that distance below the PIP distance.
        extended = sum(
            1 for tip_idx, pip_idx in finger_pairs
            if dist(wrist, world_landmarks[tip_idx]) > dist(wrist, world_landmarks[pip_idx])
        )

        # Normalise to 0.0–1.0. Each extended finger contributes 0.25,
        # so a fully open hand scores 1.0 and a closed fist scores 0.0.
        return extended / 4.0

    @staticmethod
    def _pointing_down_confidence(world_landmarks: list) -> float:
        """Returns 0.0–1.0 for a downward-pointing index finger.

        Requires the index finger to be extended and aimed below its base
        knuckle (MCP) in world space. Confidence scales with how many of the
        remaining three fingers are curled, so a clean point scores higher
        than a loose one.
        """
        def dist(a: object, b: object) -> float:
            return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) ** 0.5  # type: ignore[attr-defined]

        wrist = world_landmarks[0]
        index_mcp = world_landmarks[5]   # base knuckle of index finger
        index_pip = world_landmarks[6]   # middle knuckle of index finger
        index_tip = world_landmarks[8]   # fingertip of index finger

        # Index must be extended (tip farther from wrist than its PIP joint).
        if not dist(wrist, index_tip) > dist(wrist, index_pip):
            return 0.0

        # The index finger vector (MCP → tip) must point downward.
        # In MediaPipe world space y increases upward, so tip.y < mcp.y means
        # the finger is aimed toward the ground.
        if index_tip.y >= index_mcp.y:  # type: ignore[attr-defined]
            return 0.0

        # Confidence: proportion of the other three fingers that are curled.
        # A clean point (all others closed) scores 1.0; others extended lowers it.
        other_pairs = [(12, 10), (16, 14), (20, 18)]  # middle, ring, pinky
        curled = sum(
            1 for tip_idx, pip_idx in other_pairs
            if dist(wrist, world_landmarks[tip_idx]) <= dist(wrist, world_landmarks[pip_idx])
        )
        return curled / 3.0

    async def get_object_point_clouds(
        self,
        camera_name: str,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> List[PointCloudObject]:
        self.logger.error("`get_object_point_clouds` is not implemented")
        raise NotImplementedError()

    async def get_properties(
        self,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None
    ) -> Vision.Properties:
         return Vision.Properties(
            classifications_supported = True,
            detections_supported=False,
            object_point_clouds_supported=False,
        )


    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs
    ) -> Mapping[str, ValueTypes]:
        self.logger.error("`do_command` is not implemented")
        raise NotImplementedError()

