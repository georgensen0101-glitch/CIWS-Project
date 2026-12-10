import argparse
import math
import time
import cv2
import numpy as np
from ultralytics import YOLO
from kinematic_can_pid import PIDController, KinematicCANNode


# =========================================================================
# PARÁMETROS TÁCTICOS DEL SISTEMA CIWS
# =========================================================================
ENGINE_PATH = "yolov8n.engine"
# Clase COCO 67 = 'cell phone' (objetivo de prueba en banco).
# Cambiar a [0] cuando se cargue el modelo entrenado exclusivamente en drones.
TARGET_CLASSES = [67]
CONF_THRESHOLD = 0.45

# Zona muerta alrededor de la cruz central (px) para evitar vibración en NEMA 34
BORESIGHT_DEADBAND_PX = 8
# Cuadros máximos sin detección antes de ordenar parada de emergencia (0, 0)
LOST_TARGET_MAX_FRAMES = 15


def build_gstreamer_pipeline(sensor_id=0, width=1280, height=720, fps=60):
    """Tubería GStreamer acelerada por ISP/NVMM para cámaras MIPI CSI-2."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


def abrir_fuente_video(modo):
    """Selecciona cámara MIPI, cámara USB, archivo de video o simulador de banco."""
    if modo == "mipi":
        cap = cv2.VideoCapture(build_gstreamer_pipeline(sensor_id=0), cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap, "MIPI CSI-2 (GStreamer NVMM)"
        raise RuntimeError("No se pudo abrir nvarguscamerasrc (MIPI CAM0).")

    if modo == "usb":
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            return cap, "Cámara USB (/dev/video0)"
        raise RuntimeError("No se encontró cámara USB en /dev/video0.")

    if modo == "sim":
        return None, "Simulador Sintético + Inferencia Real TensorRT"

    if modo == "auto":
        cap_mipi = cv2.VideoCapture(build_gstreamer_pipeline(sensor_id=0), cv2.CAP_GSTREAMER)
        if cap_mipi.isOpened():
            return cap_mipi, "MIPI CSI-2 (GStreamer NVMM)"
        cap_mipi.release()

        cap_usb = cv2.VideoCapture(0)
        if cap_usb.isOpened():
            return cap_usb, "Cámara USB (/dev/video0)"
        cap_usb.release()

        return None, "Simulador Sintético + Inferencia Real TensorRT"

    # Si se pasa una ruta a un archivo .mp4 / .avi
    cap_file = cv2.VideoCapture(modo)
    if cap_file.isOpened():
        return cap_file, f"Archivo de Video ({modo})"
    raise RuntimeError(f"No se pudo abrir la fuente de video: {modo}")


def seleccionar_mejor_objetivo(resultados, cx_mira, cy_mira):
    """Elige la detección válida más cercana a la mira central."""
    mejor = None
    menor_dist = float("inf")

    for r in resultados:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            dist = math.hypot(cx - cx_mira, cy - cy_mira)
            if dist < menor_dist:
                menor_dist = dist
                mejor = (x1, y1, x2, y2, cx, cy, conf)
    return mejor


def main():
    parser = argparse.ArgumentParser(description="CIWS - Fusión Visión TensorRT + Cinemática CAN")
    parser.add_argument(
        "--source",
        default="auto",
        help="Fuente de video: 'auto', 'mipi', 'usb', 'sim' o ruta a archivo .mp4",
    )
    parser.add_argument("--channel", default="can0", help="Interfaz SocketCAN (default: can0)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Ejecutar sin ventana gráfica (ideal para consola SSH)",
    )
    args = parser.parse_args()

    print(f"[INIT] Cargando motor TensorRT: {ENGINE_PATH}...")
    model = YOLO(ENGINE_PATH, task="detect")

    print(f"[INIT] Conectando bus cinemático: {args.channel}...")
    nodo_can = KinematicCANNode(channel=args.channel)

    pid_pan = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)
    pid_tilt = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)

    cap, desc_fuente = abrir_fuente_video(args.source)
    print(f"[INIT] Fuente activa: {desc_fuente}")
    print("[RUN] Lazo cerrado Visión -> PID -> CAN iniciado. Presiona Ctrl+C o 'q' para detener.")

    frames_sin_objetivo = 0
    frame_idx = 0
    t_prev = time.monotonic()

    try:
        while True:
            t_inicio_ciclo = time.monotonic()

            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    if args.source not in ("auto", "mipi", "usb", "sim"):
                        # Reinicia reproducción si es un archivo de video
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print("[WARN] Pérdida de cuadro en cámara. Deteniendo motores...")
                    nodo_can.detener_motores()
                    break
            else:
                # Cuadro sintético 1280x720 para prueba en banco sin cámara física
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.grid = frame[::60, :] = (25, 25, 25)
                frame[:, ::60] = (25, 25, 25)

            alto, ancho = frame.shape[:2]
            cx_mira, cy_mira = ancho // 2, alto // 2

            # Inferencia real en GPU Orin con TensorRT FP16
            t_inf0 = time.monotonic()
            resultados = model(frame, classes=TARGET_CLASSES, verbose=False)
            latencia_trt_ms = (time.monotonic() - t_inf0) * 1000.0

            objetivo = seleccionar_mejor_objetivo(resultados, cx_mira, cy_mira)

            # En modo simulador sin cámara, inyecta un blanco oscilante tras correr TensorRT
            if objetivo is None and cap is None:
                sim_cx = int(cx_mira + 260 * math.sin(frame_idx * 0.04))
                sim_cy = int(cy_mira + 140 * math.cos(frame_idx * 0.03))
                objetivo = (sim_cx - 45, sim_cy - 30, sim_cx + 45, sim_cy + 30, sim_cx, sim_cy, 0.99)

            if objetivo is not None:
                frames_sin_objetivo = 0
                x1, y1, x2, y2, cx_obj, cy_obj, conf = objetivo

                raw_err_x = cx_obj - cx_mira
                raw_err_y = cy_obj - cy_mira

                # Aplicar zona muerta de retícula (Boresight Deadband)
                error_x = 0.0 if abs(raw_err_x) <= BORESIGHT_DEADBAND_PX else float(raw_err_x)
                error_y = 0.0 if abs(raw_err_y) <= BORESIGHT_DEADBAND_PX else float(raw_err_y)

                vel_pan = pid_pan.calcular_velocidad(error_x)
                vel_tilt = pid_tilt.calcular_velocidad(error_y)
                trama = nodo_can.enviar_velocidades(vel_pan, vel_tilt, armed=True)
                estado_txt = f"LOCKED (conf={conf:.2f})"
            else:
                frames_sin_objetivo += 1
                vel_pan, vel_tilt = 0.0, 0.0
                error_x, error_y = 0.0, 0.0
                if frames_sin_objetivo >= LOST_TARGET_MAX_FRAMES:
                    pid_pan.reset()
                    pid_tilt.reset()
                trama = nodo_can.detener_motores()
                estado_txt = "SEARCHING (HOLD 0,0)"

            dt_ciclo = max(1e-6, time.monotonic() - t_prev)
            fps_real = 1.0 / dt_ciclo
            t_prev = time.monotonic()

            if frame_idx % 30 == 0:
                print(
                    f"[{estado_txt}] FPS={fps_real:5.1f} | TRT={latencia_trt_ms:5.2f} ms | "
                    f"Err=({error_x:6.1f}, {error_y:6.1f}) px -> Vel=({vel_pan:6.1f}, {vel_tilt:6.1f}) | "
                    f"CAN 0x{trama.arbitration_id:X}: {trama.data.hex(' ')}"
                )

            if not args.headless:
                # Dibujar retícula central (Boresight)
                cv2.line(frame, (cx_mira - 25, cy_mira), (cx_mira + 25, cy_mira), (0, 255, 0), 2)
                cv2.line(frame, (cx_mira, cy_mira - 25), (cx_mira, cy_mira + 25), (0, 255, 0), 2)
                cv2.circle(frame, (cx_mira, cy_mira), BORESIGHT_DEADBAND_PX, (0, 255, 0), 1)

                if objetivo is not None:
                    x1, y1, x2, y2, cx_obj, cy_obj, conf = objetivo
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.circle(frame, (cx_obj, cy_obj), 5, (0, 0, 255), -1)
                    cv2.line(frame, (cx_mira, cy_mira), (cx_obj, cy_obj), (255, 180, 0), 2)

                cv2.putText(frame, f"ESTADO: {estado_txt}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"FPS: {fps_real:.1f} | TensorRT: {latencia_trt_ms:.1f} ms",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"CAN Pan: {vel_pan:6.1f} | Tilt: {vel_tilt:6.1f}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("CIWS - Fusión Visión TensorRT + CAN Bus", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[STOP] Interrupción manual recibida.")
    finally:
        if cap is not None:
            cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        nodo_can.cerrar()
        print("[SAFE] Motores detenidos (0, 0) y bus CAN cerrado correctamente.")


if __name__ == "__main__":
    main()
