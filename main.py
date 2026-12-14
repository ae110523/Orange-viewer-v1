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
frame_ready = asyncio.Condition()
model = None

status = {
    "connected": False,
    "detection_enabled": False,
    "error": "",
}


def prepare_image(image_data, fps):
    """Use the image-processing logic from your camera script."""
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

    # Run your model when a model file is supplied at startup.
    if model is not None:
        results = model(image, verbose=False)
        image = results[0].plot()

    cv2.putText(
        image,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
    )

    cv2.putText(
        image,
        f"Resolution: {resolution}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 80],
    )

    return encoded.tobytes() if success else None


async def camera_loop():
    global latest_frame, frame_number

    while True:
        try:
            print("Connecting to Amiga camera...", flush=True)

            config = proto_from_json_file(
                ROOT / "Camera_test.json",
                EventServiceConfig(),
            )

            previous_time = None

            async for event, message in EventClient(config).subscribe(
                config.subscriptions[0],
                decode=True,
            ):
                current_time = time.perf_counter()

                fps = (
                    1.0 / max(current_time - previous_time, 0.000001)
                    if previous_time is not None
                    else 0.0
                )

                previous_time = current_time

                # Process images without blocking the app's web server.
                jpeg = await asyncio.to_thread(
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
    global model

    if args.model is not None:
        from ultralytics import YOLO

        print("Loading detection model...", flush=True)
        model = await asyncio.to_thread(YOLO, str(args.model))
        status["detection_enabled"] = True

    camera_task = asyncio.create_task(camera_loop())

    try:
        yield
    finally:
        camera_task.cancel()

        with suppress(asyncio.CancelledError):
            await camera_task


app = FastAPI(lifespan=lifespan)


@app.get("/api/status")
async def get_status():
    return status


async def video_frames():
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

    # Retained for compatibility with the template launcher command.
    # Camera settings are read from Camera_test.json instead.
    parser.add_argument("--config", type=Path)
    parser.add_argument("--port", type=int, default=8042)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--model", type=Path)

    args = parser.parse_args()

    build_directory = ROOT / "ts" / "dist"

    if build_directory.exists():
        app.mount(
            "/",
            StaticFiles(directory=build_directory, html=True),
        )

    uvicorn.run(app, host="0.0.0.0", port=args.port)
