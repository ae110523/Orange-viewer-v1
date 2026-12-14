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
from contextlib import asynccontextmanager, suppress
from pathlib import Path
import time

import cv2
import numpy as np
import uvicorn

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from farm_ng.core.event_client import EventClient
from farm_ng.core.event_service_pb2 import EventServiceConfig
from farm_ng.core.events_file_reader import proto_from_json_file


ROOT = Path(__file__).resolve().parent

latest_frame = None
frame_number = 0
frame_ready = None
model = None

status = {
    "connected": False,
    "detection_enabled": False,
    "error": "",
}


def prepare_image(image_data, fps):
    """Decode, resize, detect citrus, and prepare a display frame."""
    image = cv2.imdecode(
        np.frombuffer(image_data, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        return None

    height, width = image.shape[:2]

    resolutions = {
        (3840, 2160): "4K UHD",
        (1920, 1080): "1080p Full HD",
        (1280, 720): "720p HD",
        (640, 480): "VGA",
    }

    resolution = resolutions.get(
        (width, height),
        f"{width} x {height}",
    )

    # Reduce the work needed for drawing and JPEG encoding.
    if width > 640:
        display_height = max(1, round(height * 640 / width))
        image = cv2.resize(
            image,
            (640, display_height),
            interpolation=cv2.INTER_AREA,
        )

    if model is not None:
        results = model(
            image,
            imgsz=256,
            verbose=False,
        )
        image = results[0].plot()

    cv2.putText(
        image,
        f"FPS: {fps:.1f}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    cv2.putText(
        image,
        f"Camera resolution: {resolution}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 80],
    )

    if not success:
        return None

    return encoded.tobytes()


async def camera_loop():
    """Receive and process frames for all connected viewers."""
    global latest_frame, frame_number

    while True:
        try:
            print("Connecting to Amiga camera...", flush=True)

            config = proto_from_json_file(
                ROOT / "Camera_test.json",
                EventServiceConfig(),
            )

            previous_time = None
            loop = asyncio.get_running_loop()

            async for _, message in EventClient(config).subscribe(
                config.subscriptions[0],
                decode=True,
            ):
                current_time = time.perf_counter()

                if previous_time is None:
                    fps = 0.0
                else:
                    elapsed = current_time - previous_time
                    fps = 1.0 / max(elapsed, 0.000001)

                previous_time = current_time

                # Compatible with Python 3.8.
                jpeg = await loop.run_in_executor(
                    None,
                    prepare_image,
                    message.image_data,
                    fps,
                )

                if jpeg is None:
                    continue

                async with frame_ready:
                    latest_frame = jpeg
                    frame_number += 1
                    status["connected"] = True
                    status["error"] = ""
                    frame_ready.notify_all()

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            status["error"] = str(exc)
            print(f"Camera error: {exc}", flush=True)

        status["connected"] = False
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(app):
    """Initialize the camera and optional model."""
    global model, frame_ready, latest_frame, frame_number

    frame_ready = asyncio.Condition()
    latest_frame = None
    frame_number = 0
    model = None

    status["connected"] = False
    status["detection_enabled"] = False
    status["error"] = ""

    if args.model is not None:
        from ultralytics import YOLO

        print("Loading detection model...", flush=True)

        model = await asyncio.get_running_loop().run_in_executor(
            None,
            YOLO,
            str(args.model),
        )

        status["detection_enabled"] = True

    camera_task = asyncio.create_task(camera_loop())

    try:
        yield
    finally:
        camera_task.cancel()

        with suppress(asyncio.CancelledError):
            await camera_task

        status["connected"] = False


app = FastAPI(lifespan=lifespan)


@app.get("/api/status")
async def get_status():
    return status


async def video_frames():
    """Send each new processed frame to the browser."""
    last_number = -1

    while True:
        async with frame_ready:
            await frame_ready.wait_for(
                lambda: latest_frame is not None
                and frame_number != last_number
            )

            jpeg = latest_frame
            last_number = frame_number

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
    # Camera settings are read from Camera_test.json.
    parser.add_argument("--config", type=Path)

    parser.add_argument(
        "--port",
        type=int,
        default=8042,
    )

    # Accepted for compatibility; the built interface is served below.
    parser.add_argument(
        "--debug",
        action="store_true",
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
