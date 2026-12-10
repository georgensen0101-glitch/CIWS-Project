import argparse
import math
import time
import cv2
import numpy as np
from ultralytics import YOLO
from cabin_udp_receiver import CabinUDPReceiver
from kinematic_can_pid import PIDController, KinematicCANNode


# =========================================================================
# PARÁMETROS TÁCTICOS DEL SISTEMA CIWS
# =========================================================================
ENGINE_PATH = "yolov8n.engine"
TARGET_CLASSES = [67]  # 67 = cell phone (prueba); cambiar a [0] para modelo de drones
CONF_THRESHOLD = 0.45

BORESIGHT_DEADBAND_PX = 8
LOST_TARGET_MAX_FRAMES = 15


def build_gstreamer_pipeline(sensor_id=0, width=1280, height=720, fps=60):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


def abrir_fuente_video(modo):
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

    cap_file = cv2.VideoCapture(modo)
    if cap_file.isOpened():
        return cap_file, f"Archivo de Video ({modo})"
    raise RuntimeError(f"No se pudo abrir la fuente de video: {modo}")


def seleccionar_mejor_objetivo(resultados, cx_mira, cy_mira):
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
    parser = argparse.ArgumentParser(description="CIWS - Visión TensorRT + Cabina UDP + CAN Bus")
    parser.add_argument("--source", default="auto", help="'auto', 'mipi', 'usb', 'sim' o ruta de video")
    parser.add_argument("--channel", default="can0", help="Interfaz SocketCAN (default: can0)")
    parser.add_argument("--udp-port", type=int, default=5005, help="Puerto UDP de cabina (default: 5005)")
    parser.add_argument("--headless", action="store_true", help="Ejecutar sin ventana gráfica")
    args = parser.parse_args()

    print(f"[INIT] Cargando motor TensorRT: {ENGINE_PATH}...")
    model = YOLO(ENGINE_PATH, task="detect")

    print(f"[INIT] Conectando bus cinemático: {args.channel}...")
    nodo_can = KinematicCANNode(channel=args.channel)

    print(f"[INIT] Iniciando receptor UDP de cabina en puerto {args.udp_port}...")
    cabina = CabinUDPReceiver(port=args.udp_port)
    cabina.start()

    pid_pan = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)
    pid_tilt = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)

    cap, desc_fuente = abrir_fuente_video(args.source)
    print(f"[INIT] Fuente activa: {desc_fuente}")
    print("[RUN] Sistema CIWS operativo (Estado inicial: STANDBY). Ctrl+C o 'q' para salir.")

    auto_lock_activo = False
    frames_sin_objetivo = 0
    frame_idx = 0
    t_prev = time.monotonic()

    try:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    if args.source not in ("auto", "mipi", "usb", "sim"):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    nodo_can.detener_motores()
                    break
            else:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                frame[::60, :] = (25, 25, 25)
                frame[:, ::60] = (25, 25, 25)

            alto, ancho = frame.shape[:2]
            cx_mira, cy_mira = ancho // 2, alto // 2

            # 1. Leer estado instantáneo de la cabina (UDP Thread)
            estado_cabina = cabina.obtener_estado()

            # 2. Ejecutar inferencia en GPU Orin (TensorRT FP16)
            t_inf0 = time.monotonic()
            resultados = model(frame, classes=TARGET_CLASSES, verbose=False)
            latencia_trt_ms = (time.monotonic() - t_inf0) * 1000.0

            objetivo = seleccionar_mejor_objetivo(resultados, cx_mira, cy_mira)

            if objetivo is None and cap is None:
                sim_cx = int(cx_mira + 260 * math.sin(frame_idx * 0.04))
                sim_cy = int(cy_mira + 140 * math.cos(frame_idx * 0.03))
                objetivo = (sim_cx - 45, sim_cy - 30, sim_cx + 45, sim_cy + 30, sim_cx, sim_cy, 0.99)

            # 3. Máquina de Estados Táctica (Fly-By-Wire Override)
            error_x, error_y = 0.0, 0.0
            vel_pan, vel_tilt = 0.0, 0.0

            if estado_cabina["e_stop"]:
                auto_lock_activo = False
                pid_pan.reset()
                pid_tilt.reset()
                trama = nodo_can.detener_motores()
                estado_txt = "E-STOP (PARADA EMERGENCIA)"

            elif estado_cabina["override_manual"]:
                # Prioridad absoluta al operador: cancela cualquier tracking autónomo
                if auto_lock_activo:
                    auto_lock_activo = False
                    pid_pan.reset()
                    pid_tilt.reset()
                vel_pan = estado_cabina["vel_pan"]
                vel_tilt = estado_cabina["vel_tilt"]
                trama = nodo_can.enviar_velocidades(vel_pan, vel_tilt, armed=True)
                estado_txt = "MANUAL (JOYSTICK OVERRIDE)"

            else:
                # Joystick en zona muerta: evaluar pulso de enganche (Lock-on)
                if estado_cabina["lock_trigger"]:
                    if not auto_lock_activo and objetivo is not None:
                        auto_lock_activo = True
                        frames_sin_objetivo = 0
                        pid_pan.reset()
                        pid_tilt.reset()
                    else:
                        auto_lock_activo = False
                        pid_pan.reset()
                        pid_tilt.reset()

                if auto_lock_activo:
                    if objetivo is not None:
                        frames_sin_objetivo = 0
                        _, _, _, _, cx_obj, cy_obj, conf = objetivo
                        raw_err_x = cx_obj - cx_mira
                        raw_err_y = cy_obj - cy_mira
                        error_x = 0.0 if abs(raw_err_x) <= BORESIGHT_DEADBAND_PX else float(raw_err_x)
                        error_y = 0.0 if abs(raw_err_y) <= BORESIGHT_DEADBAND_PX else float(raw_err_y)

                        vel_pan = pid_pan.calcular_velocidad(error_x)
                        vel_tilt = pid_tilt.calcular_velocidad(error_y)
                        trama = nodo_can.enviar_velocidades(vel_pan, vel_tilt, armed=True)
                        estado_txt = f"AUTO-LOCKED (conf={conf:.2f})"
                    else:
                        frames_sin_objetivo += 1
                        trama = nodo_can.detener_motores()
                        if frames_sin_objetivo >= LOST_TARGET_MAX_FRAMES:
                            auto_lock_activo = False
                            pid_pan.reset()
                            pid_tilt.reset()
                            estado_txt = "STANDBY (TARGET LOST)"
                        else:
                            estado_txt = f"AUTO-COAST ({frames_sin_objetivo}/{LOST_TARGET_MAX_FRAMES})"
                else:
                    trama = nodo_can.detener_motores()
                    estado_txt = "STANDBY (LISTO PARA LOCK-ON)"

            dt_ciclo = max(1e-6, time.monotonic() - t_prev)
            fps_real = 1.0 / dt_ciclo
            t_prev = time.monotonic()

            if frame_idx % 25 == 0:
                cab_link = "ON" if estado_cabina["enlace_activo"] else "OFF"
                arm_txt = "ARMED" if estado_cabina["master_arm"] else "SAFE"
                print(
                    f"[{estado_txt}] CAB:{cab_link}({arm_txt}) | FPS:{fps_real:5.1f} | "
                    f"TRT:{latencia_trt_ms:5.2f}ms | Vel:({vel_pan:6.1f},{vel_tilt:6.1f}) | "
                    f"CAN 0x{trama.arbitration_id:X}:{trama.data.hex(' ')}"
                )

            if not args.headless:
                color_mira = (0, 0, 255) if auto_lock_activo else (0, 255, 0)
                cv2.line(frame, (cx_mira - 25, cy_mira), (cx_mira + 25, cy_mira), color_mira, 2)
                cv2.line(frame, (cx_mira, cy_mira - 25), (cx_mira, cy_mira + 25), color_mira, 2)
                cv2.circle(frame, (cx_mira, cy_mira), BORESIGHT_DEADBAND_PX, color_mira, 1)

                if objetivo is not None:
                    x1, y1, x2, y2, cx_obj, cy_obj, conf = objetivo
                    color_box = (0, 0, 255) if auto_lock_activo else (0, 220, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)
                    cv2.circle(frame, (cx_obj, cy_obj), 5, color_box, -1)
                    if auto_lock_activo:
                        cv2.line(frame, (cx_mira, cy_mira), (cx_obj, cy_obj), (255, 180, 0), 2)

                cv2.putText(frame, f"MODO: {estado_txt}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"CABINA UDP: {'CONECTADA' if estado_cabina['enlace_activo'] else 'SIN SENAL'} | "
                    f"MASTER ARM: {'ARMADO' if estado_cabina['master_arm'] else 'SEGURO'}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0) if estado_cabina["enlace_activo"] else (120, 120, 120),
                    2,
                )
                cv2.putText(
                    frame,
                    f"FPS: {fps_real:.1f} | TRT: {latencia_trt_ms:.1f} ms | CAN Vel: ({vel_pan:5.1f}, {vel_tilt:5.1f})",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("CIWS - Control Integrado (Vision + Cabina + CAN)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[STOP] Interrupción manual recibida.")
    finally:
        cabina.stop()
        if cap is not None:
            cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        nodo_can.cerrar()
        print("[SAFE] Cabina desconectada, motores en (0,0) y CAN cerrado.")


if __name__ == "__main__":
    main()
