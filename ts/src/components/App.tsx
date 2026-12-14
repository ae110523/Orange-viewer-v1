import { useEffect, useState } from "react";
import ExitButton from "./ExitButton";

type CameraStatus = {
  connected: boolean;
  detection_enabled: boolean;
  error: string;
};

function App() {
  const [status, setStatus] = useState<CameraStatus>({
    connected: false,
    detection_enabled: false,
    error: "",
  });

  useEffect(() => {
    const controller = new AbortController();

    async function updateStatus() {
      try {
        const response = await fetch("/api/status", {
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error("Could not read camera status");
        }

        const nextStatus: CameraStatus = await response.json();
        setStatus(nextStatus);
      } catch {
        if (!controller.signal.aborted) {
          setStatus({
            connected: false,
            detection_enabled: false,
            error: "Cannot reach the app server",
          });
        }
      }
    }

    void updateStatus();
    const timer = window.setInterval(updateStatus, 2000);

    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, []);

  return (
    <main
      style={{
        minHeight: "100vh",
        boxSizing: "border-box",
        background: "#151515",
        color: "white",
        padding: "20px",
        fontFamily: "Arial, sans-serif",
      }}
    >
      <h1 style={{ marginTop: 0 }}>Orange Viewer</h1>

      <p role="status">
        Camera: {status.connected ? "Connected" : "Waiting for video"}
        {" | "}
        Detection: {status.detection_enabled ? "On" : "Off"}
      </p>

      {status.error && (
        <p style={{ color: "#ffb4a9" }}>{status.error}</p>
      )}

      <img
        src="/api/video"
        alt="Live Amiga camera feed"
        style={{
          display: "block",
          width: "100%",
          maxHeight: "72vh",
          objectFit: "contain",
          background: "black",
          borderRadius: "8px",
        }}
      />

      <ExitButton />
    </main>
  );
}

export default App;
