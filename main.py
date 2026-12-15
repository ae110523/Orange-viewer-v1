# Copyright (c) farm-ng, inc.
#
# Licensed under the Amiga Development Kit License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/farm-ng/amiga-dev-kit/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import time

import cv2
import numpy as np
import uvicorn

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from farm_ng.core.event_client import EventClient
from farm_ng.core.event_service_pb2 import EventServiceConfig
from farm_ng.core.events_file_reader import proto_from_json_file


ROOT = Path(__file__).resolve().parent

DISPLAY_WIDTH = 640
DISPLAY_FPS_LIMIT = 15
MODEL_IMAGE_SIZE = 256
BOX_MAX_AGE = 1.0


class CameraState:
    def __init__(self):
        self.raw_ready = asyncio.Condition()
        self.video_ready = asyncio.Condition()

        self.raw_image = None
        self.raw_number = 0
        self.raw_received_at = 0.0

        self.jpeg = None
        self.video_number = 0

        self.boxes = []
        self.box_source_time = 0.0
        self.detection_fps = 0.0

        self.connected = False
        self.error = ""
        self.detection_error = ""
        self.model = None


state = None


def decode_image(image_data):
    image = cv2.imdecode(
        np.frombuffer(image_data, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError("Could not decode camera image")

    height, width = image.shape[:2]
    original_resolution = f"{width} x {height}"

    if width > DISPLAY_WIDTH:
        display_height = max(
            1,
            round(height * DISPLAY_WIDTH / width),
        )

        image = cv2.resize(
            image,
            (DISPLAY_WIDTH, display_height),
            interpolation=cv2.INTER_AREA,
        )

    return image, original_resolution


def detect_objects(image_data):
    """Run YOLO separately from the video display."""
    image, _ = decode_image(image_data)

    result = state.model(
        image,
        imgsz=MODEL_IMAGE_SIZE,
        verbose=False,
    )[0]

    boxes = []

    if result.boxes is not None:
        all_coordinates = result.boxes.xyxyn.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()

        for coordinates, confidence, class_id in zip(
            all_coordinates,
            confidences,
            classes,
        ):
            label = result.names[int(class_id)]

            boxes.append(
                (coordinates, label, float(confidence))
            )

    return boxes


def render_image(
    image_data,
    boxes,
    box_source_time,
    video_fps,
    detection_fps,
    detection_enabled,
):
    """Draw recent detections onto the current video frame."""
    image, resolution = decode_image(image_data)

    height, width = image.shape[:2]
    box_age = time.perf_counter() - box_source_time

    if detection_enabled and box_age <= BOX_MAX_AGE:
        for coordinates, label, confidence in boxes:
            x1, y1, x2, y2 = coordinates

            x1 = max(0, min(width - 1, round(x1 * width)))
            y1 = max(0, min(height - 1, round(y1 * height)))
            x2 = max(0, min(width - 1, round(x2 * width)))
            y2 = max(0, min(height - 1, round(y2 * height)))

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                image,
                f"{label} {confidence:.2f}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    if not detection_enabled:
        detection_text = "Detection: Off"
    elif box_source_time == 0:
        detection_text = "Detection: Waiting..."
    elif box_age > BOX_MAX_AGE:
        detection_text = "Detection: Waiting for recent results"
    else:
        detection_text = (
            f"Detection: {detection_fps:.1f} FPS"
            f" | Box age: {box_age:.1f}s"
        )

    lines = [
        f"Video: {video_fps:.1f} FPS",
        detection_text,
        f"Camera resolution: {resolution}",
    ]

    # Solid background improves status text readability.
    cv2.rectangle(
        image,
        (0, 0),
        (width - 1, min(95, height - 1)),
        (0, 0, 0),
        thickness=-1,
    )

    for index, text in enumerate(lines):
        cv2.putText(
            image,
            text,
            (12, 27 + index * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 75],
    )

    if not success:
        raise ValueError("Could not encode display image")

    return encoded.tobytes()


async def newest_camera_frame(last_number):
    """Return the newest frame without keeping an application queue."""
    async with state.raw_ready:
        await state.raw_ready.wait_for(
            lambda: state.raw_image is not None
            and state.raw_number != last_number
        )

        return (
            state.raw_image,
            state.raw_number,
            state.raw_received_at,
        )


async def camera_loop():
    """Receive camera messages without waiting for detection."""
    while True:
        try:
            print("Connecting to Amiga camera...", flush=True)

            config = proto_from_json_file(
                ROOT / "Camera_test.json",
                EventServiceConfig(),
            )

            async for _, message in EventClient(config).subscribe(
                config.subscriptions[0],
                decode=True,
            ):
                async with state.raw_ready:
                    state.raw_image = bytes(message.image_data)
                    state.raw_number += 1
                    state.raw_received_at = time.perf_counter()

                    state.connected = True
                    state.error = ""

                    state.raw_ready.notify_all()

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            state.error = str(exc)
            print(f"Camera error: {exc}", flush=True)

        state.connected = False
        await asyncio.sleep(2)


async def detection_loop():
    """Run detection on the newest available camera frame."""
    last_number = -1
    loop = asyncio.get_running_loop()

    while True:
        image_data, last_number, received_at = (
            await newest_camera_frame(last_number)
        )

        try:
            started = time.perf_counter()

            boxes = await loop.run_in_executor(
                None,
                detect_objects,
                image_data,
            )

            elapsed = time.perf_counter() - started

            state.boxes = boxes
            state.box_source_time = received_at
            state.detection_fps = 1.0 / max(elapsed, 0.000001)
            state.detection_error = ""

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            state.detection_error = str(exc)
            state.boxes = []
            state.box_source_time = 0.0

            print(f"Detection error: {exc}", flush=True)
            await asyncio.sleep(1)


async def display_loop():
    """Prepare video independently of detection."""
    last_number = -1
    previous_time = None
    loop = asyncio.get_running_loop()

    while True:
        image_data, last_number, _ = (
            await newest_camera_frame(last_number)
        )

        started = time.perf_counter()

        if previous_time is None:
            video_fps = 0.0
        else:
            video_fps = 1.0 / max(
                started - previous_time,
                0.000001,
            )

        previous_time = started

        try:
            jpeg = await loop.run_in_executor(
                None,
                render_image,
                image_data,
                state.boxes,
                state.box_source_time,
                video_fps,
                state.detection_fps,
                state.model is not None,
            )

            async with state.video_ready:
                state.jpeg = jpeg
                state.video_number += 1
                state.video_ready.notify_all()

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            state.error = str(exc)
            print(f"Display error: {exc}", flush=True)
            await asyncio.sleep(1)

        elapsed = time.perf_counter() - started

        await asyncio.sleep(
            max(0, 1.0 / DISPLAY_FPS_LIMIT - elapsed)
        )


@asynccontextmanager
async def lifespan(app):
    global state

    # Create asyncio conditions inside the running event loop.
    state = CameraState()

    if args.model is not None:
        from ultralytics import YOLO

        print("Loading detection model...", flush=True)

        state.model = (
            await asyncio.get_running_loop().run_in_executor(
                None,
                YOLO,
                str(args.model),
            )
        )

    tasks = [
        asyncio.create_task(camera_loop()),
        asyncio.create_task(display_loop()),
    ]

    if state.model is not None:
        tasks.append(asyncio.create_task(detection_loop()))

    try:
        yield
    finally:
        for task in tasks:
            task.cancel()

        await asyncio.gather(*tasks, return_exceptions=True)
        state.connected = False


app = FastAPI(lifespan=lifespan)

# Allow the launcher to access this app from a different port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
async def get_status():
    return {
        "connected": state.connected,
        "detection_enabled": state.model is not None,
        "error": state.detection_error or state.error,
    }


async def video_frames():
    last_number = -1

    while True:
        async with state.video_ready:
            await state.video_ready.wait_for(
                lambda: state.jpeg is not None
                and state.video_number != last_number
            )

            jpeg = state.jpeg
            last_number = state.video_number

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg
            + b"\r\n"
        )


@app.get("/api/video")
async def video():
    return StreamingResponse(
        video_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Accepted for compatibility with the template launcher.
    # Camera settings come from Camera_test.json.
    parser.add_argument("--config", type=Path)
    parser.add_argument("--debug", action="store_true")

    parser.add_argument(
        "--port",
        type=int,
        default=8042,
    )

    parser.add_argument(
        "--model",
        type=Path,
        help="Optional path to your YOLO .pt model",
    )

    args = parser.parse_args()

    build_directory = ROOT / "ts" / "dist"

    if build_directory.exists():
        app.mount(
            "/",
            StaticFiles(
                directory=str(build_directory),
                html=True,
            ),
        )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=args.port,
    )
