import argparse
import glob
import math
import os
import threading
import time
import cv2
import numpy as np


def gstreamer_argus_pipeline(sensor_id=0, width=1280, height=720, fps=60):
    """Tubería GStreamer acelerada por ISP/NVMM para sensores MIPI CSI-2 vía Argus."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


def gstreamer_v4l2_thermal_pipeline(device="/dev/video1", width=640, height=512, fps=50):
    """Tubería GStreamer de baja latencia para núcleos térmicos LWIR (640x512) vía V4L2."""
    return (
        f"v4l2src device={device} ! "
        f"video/x-raw, width={width}, height={height}, framerate={fps}/1 ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


class CameraStreamWorker:
    """Hilo dedicado de captura continua sin bloqueo para un canal de video."""

    def __init__(self, name, mode="auto", sensor_id=0, device="/dev/video0", width=1280, height=720, fps=60, is_thermal=False):
        self.name = name
        self.mode = mode
        self.sensor_id = sensor_id
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.is_thermal = is_thermal

        self._cap = None
        self._source_desc = "No inicializado"
        self._is_synthetic = False

        self._lock = threading.Lock()
        self._frame = None
        self._timestamp = 0.0
        self._frame_count = 0
        self._measured_fps = 0.0
        self._running = False
        self._thread = None

    def _open_capture(self):
        if self.mode == "sim":
            self._is_synthetic = True
            self._source_desc = f"Simulador {'Térmico LWIR 640x512' if self.is_thermal else 'Óptico EO 1280x720'}"
            return

        # 1. Intentar MIPI CSI-2 vía NVIDIA Argus ISP
        if self.mode in ("auto", "mipi", "argus"):
            pipe = gstreamer_argus_pipeline(self.sensor_id, self.width, self.height, self.fps)
            cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                self._cap = cap
                self._source_desc = f"MIPI CSI-2 Argus (sensor-id={self.sensor_id})"
                return
            cap.release()
            if self.mode in ("mipi", "argus"):
                raise RuntimeError(f"[{self.name}] Falló apertura Argus en sensor-id={self.sensor_id}")

        # 2. Intentar V4L2 directo (típico en núcleos térmicos LWIR 640x512 sin ISP Bayer)
        if self.mode in ("auto", "v4l2") and os.path.exists(self.device):
            pipe_v4l2 = gstreamer_v4l2_thermal_pipeline(self.device, self.width, self.height, self.fps)
            cap_v4l2 = cv2.VideoCapture(pipe_v4l2, cv2.CAP_GSTREAMER)
            if cap_v4l2.isOpened():
                self._cap = cap_v4l2
                self._source_desc = f"MIPI/V4L2 Directo ({self.device})"
                return
            cap_v4l2.release()

            cap_std = cv2.VideoCapture(self.device)
            if cap_std.isOpened():
                self._cap = cap_std
                self._source_desc = f"V4L2 Estándar ({self.device})"
                return
            cap_std.release()
            if self.mode == "v4l2":
                raise RuntimeError(f"[{self.name}] No se pudo abrir {self.device}")

        # 3. Respaldo automático a simulador de banco si no hay hardware conectado
        self._is_synthetic = True
        self._source_desc = f"Simulador Banco {'LWIR 640x512' if self.is_thermal else 'EO 1280x720'}"

    def _generate_synthetic_frame(self, idx):
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cx = int(self.width // 2 + (self.width * 0.22) * math.sin(idx * 0.04))
        cy = int(self.height // 2 + (self.height * 0.18) * math.cos(idx * 0.03))

        if self.is_thermal:
            # Simula firma térmica White-Hot (núcleo caliente de motores/batería)
            frame[:, :] = (18, 18, 22)
            cv2.circle(frame, (cx, cy), 14, (190, 190, 190), -1)
            cv2.circle(frame, (cx, cy), 6, (255, 255, 255), -1)
            cv2.putText(frame, "LWIR 75mm | 640x512 | WHITE-HOT", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        else:
            # Simula escena óptica diurna/NIR con cuadrícula de referencia
            frame[::60, :] = (28, 32, 28)
            frame[:, ::60] = (28, 32, 28)
            cv2.rectangle(frame, (cx - 36, cy - 22), (cx + 36, cy + 22), (180, 200, 180), 2)
            cv2.putText(frame, "EO 90x NIR | 1280x720 | MIPI", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)

        return frame

    def start(self):
        if self._running:
            return
        self._open_capture()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        t_fps = time.monotonic()
        local_count = 0

        while self._running:
            if self._is_synthetic:
                frame = self._generate_synthetic_frame(self._frame_count)
                time.sleep(1.0 / max(1, self.fps))
            else:
                ok, frame = self._cap.read()
                if not ok:
                    time.sleep(0.005)
                    continue

            now = time.monotonic()
            local_count += 1
            if (now - t_fps) >= 1.0:
                with self._lock:
                    self._measured_fps = local_count / (now - t_fps)
                local_count = 0
                t_fps = now

            with self._lock:
                self._frame = frame
                self._timestamp = now
                self._frame_count += 1

    def read(self):
        """Devuelve (frame, timestamp, fps_real, es_sintetico) sin bloquear el hilo principal."""
        with self._lock:
            if self._frame is None:
                return None, 0.0, 0.0, self._is_synthetic
            return self._frame.copy(), self._timestamp, self._measured_fps, self._is_synthetic

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._cap is not None:
            self._cap.release()

    @property
    def description(self):
        return self._source_desc


class BiSpectrumCameraSystem:
    """Gestor sincronizado de los canales Óptico (CAM0) y Térmico (CAM1)."""

    def __init__(self, optical_mode="auto", thermal_mode="auto"):
        self.optical = CameraStreamWorker(
            name="CAM0-OPTICAL",
            mode=optical_mode,
            sensor_id=0,
            device="/dev/video0",
            width=1280,
            height=720,
            fps=60,
            is_thermal=False,
        )
        self.thermal = CameraStreamWorker(
            name="CAM1-THERMAL",
            mode=thermal_mode,
            sensor_id=1,
            device="/dev/video1",
            width=640,
            height=512,
            fps=50,
            is_thermal=True,
        )

    def start(self):
        self.optical.start()
        self.thermal.start()

    def read_both(self):
        opt_data = self.optical.read()
        thm_data = self.thermal.read()
        return opt_data, thm_data

    def stop(self):
        self.optical.stop()
        self.thermal.stop()


def diagnosticar_dispositivos_video():
    dispositivos = sorted(glob.glob("/dev/video*"))
    gstreamer_ok = "GStreamer:                   YES" in cv2.getBuildInformation()
    print(f"[DIAG] OpenCV con soporte GStreamer: {gstreamer_ok}")
    print(f"[DIAG] Nodos /dev/video* detectados: {dispositivos if dispositivos else 'Ninguno (modo banco listo)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba de Ingesta Bi-Espectro GStreamer (CAM0 + CAM1)")
    parser.add_argument("--optical", default="auto", help="'auto', 'mipi', 'v4l2', 'sim'")
    parser.add_argument("--thermal", default="auto", help="'auto', 'mipi', 'v4l2', 'sim'")
    parser.add_argument("--with-yolo", action="store_true", help="Ejecuta inferencia TensorRT en ambos flujos")
    args = parser.parse_args()

    diagnosticar_dispositivos_video()

    model = None
    if args.with_yolo:
        from ultralytics import YOLO
        print("[INIT] Cargando yolov8n.engine para inferencia dual...")
        model = YOLO("yolov8n.engine", task="detect")

    sistema = BiSpectrumCameraSystem(optical_mode=args.optical, thermal_mode=args.thermal)
    sistema.start()
    print(f"[CAM0] {sistema.optical.description}")
    print(f"[CAM1] {sistema.thermal.description}")

    time.sleep(0.3)  # Esperar primeros cuadros de ambos hilos

    try:
        for step in range(150):
            t0 = time.monotonic()
            (frame_opt, ts_opt, fps_opt, sim_opt), (frame_thm, ts_thm, fps_thm, sim_thm) = sistema.read_both()

            if frame_opt is None or frame_thm is None:
                time.sleep(0.01)
                continue

            trt_ms = 0.0
            if model is not None:
                t_inf = time.monotonic()
                # Inferencia secuencial ultrarrápida sobre ambos espectros
                _res_opt = model(frame_opt, verbose=False)
                _res_thm = model(frame_thm, verbose=False)
                trt_ms = (time.monotonic() - t_inf) * 1000.0

            if step % 25 == 0:
                print(
                    f"[{step:03d}] EO: {frame_opt.shape[1]}x{frame_opt.shape[0]} ({fps_opt:4.1f} FPS) | "
                    f"IR: {frame_thm.shape[1]}x{frame_thm.shape[0]} ({fps_thm:4.1f} FPS) | "
                    f"TRT Dual: {trt_ms:5.2f} ms"
                )
            time.sleep(0.015)
    except KeyboardInterrupt:
        pass
    finally:
        sistema.stop()
        print("[SAFE] Hilos de ingesta Bi-Espectro detenidos.")
