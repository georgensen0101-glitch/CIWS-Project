import argparse
import math
import time
import cv2
import numpy as np
from ultralytics import YOLO
from cabin_can_receiver import CabinCANReceiver, DEFAULT_CAN_ID
from kinematic_can_pid import PIDController, KinematicCANNode


# =========================================================================
# PARÁMETROS TÁCTICOS DEL SISTEMA CIWS
# =========================================================================
ENGINE_PATH = "yolov8n.engine"
TARGET_CLASSES = [67]  # 67 = cell phone (prueba); cambiar a [0] para drones
CONF_THRESHOLD = 0.45

BORESIGHT_DEADBAND_PX = 8
LOST_TARGET_MAX_FRAMES = 15

# La Waveshare ya aplica zona muerta del 8% y curva expo en el Joystick2.
MANUAL_DEADBAND = 0.02
CABIN_TIMEOUT_S = 0.30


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
    parser = argparse.ArgumentParser(description="CIWS - Visión TensorRT + Cabina CAN (0x150) + Control CAN")
    parser.add_argument("--source", default="auto", help="'auto', 'mipi', 'usb', 'sim' o ruta de video")
    parser.add_argument("--channel", default="can0", help="Interfaz SocketCAN (default: can0)")
    parser.add_argument(
        "--cabin-id",
        type=lambda s: int(s, 0),
        default=DEFAULT_CAN_ID,
        help="ID CAN de la consola Waveshare (default: 0x150)",
    )
    parser.add_argument(
        "--max-vel",
        type=float,
        default=250.0,
        help="Velocidad máxima manual (unidades de kinematic_can_pid, default: 250.0)",
    )
    parser.add_argument("--invert-pan", action="store_true", help="Invierte el signo del eje PAN (manual y PID)")
    parser.add_argument("--invert-tilt", action="store_true", help="Invierte el signo del eje TILT (manual y PID)")
    parser.add_argument("--headless", action="store_true", help="Ejecutar sin ventana gráfica")
    args = parser.parse_args()

    sign_pan = -1.0 if args.invert_pan else 1.0
    sign_tilt = -1.0 if args.invert_tilt else 1.0

    print(f"[INIT] Cargando motor TensorRT: {ENGINE_PATH}...")
    model = YOLO(ENGINE_PATH, task="detect")

    print(f"[INIT] Conectando bus cinemático: {args.channel}...")
    nodo_can = KinematicCANNode(channel=args.channel,
                                pan_limits=(-15.0, 15.0),
                                tilt_limits=(-15.0, 15.0),
                                require_encoders=True,
                                enable_cl86h_alarms=True,
                               )

    print(f"[INIT] Iniciando receptor CAN de cabina en {args.channel} (ID 0x{args.cabin_id:03X})...")
    cabina = CabinCANReceiver(channel=args.channel, can_id=args.cabin_id, timeout_s=CABIN_TIMEOUT_S)
    cabina.start()

    pid_pan = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=args.max_vel)
    pid_tilt = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=args.max_vel)

    cap, desc_fuente = abrir_fuente_video(args.source)
    print(f"[INIT] Fuente activa: {desc_fuente}")
    print(
        f"[INIT] max_vel={args.max_vel:.1f} | sign_pan={sign_pan:+.0f} | sign_tilt={sign_tilt:+.0f}"
    )
    print("[RUN] Sistema CIWS operativo (failsafe inicial hasta recibir CAN 0x150). Ctrl+C o 'q' para salir.")

    auto_lock_activo = False
    # Arranca bloqueado para no mover la torreta si la cabina ya venía con LOCK:ON al iniciar.
    lock_bloqueado_por_override = True
    frames_sin_objetivo = 0
    frame_idx = 0
    prev_estado_clave = None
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

            # 1. Leer estado instantáneo de la cabina (Hilo CAN 0x150)
            cab = cabina.get_state()

            # 2. Ejecutar inferencia en GPU Orin (TensorRT FP16)
            t_inf0 = time.monotonic()
            resultados = model(frame, classes=TARGET_CLASSES, verbose=False)
            latencia_trt_ms = (time.monotonic() - t_inf0) * 1000.0

            objetivo = seleccionar_mejor_objetivo(resultados, cx_mira, cy_mira)

            if objetivo is None and cap is None:
                sim_cx = int(cx_mira + 260 * math.sin(frame_idx * 0.04))
                sim_cy = int(cy_mira + 140 * math.cos(frame_idx * 0.03))
                objetivo = (sim_cx - 45, sim_cy - 30, sim_cx + 45, sim_cy + 30, sim_cx, sim_cy, 0.99)

            # 3. Máquina de Estados Táctica (Fly-By-Wire sobre CAN 0x150)
            error_x, error_y = 0.0, 0.0
            vel_pan, vel_tilt = 0.0, 0.0
            pan_cmd = cab.pan if (cab.joy_ok and abs(cab.pan) > MANUAL_DEADBAND) else 0.0
            tilt_cmd = cab.tilt if (cab.joy_ok and abs(cab.tilt) > MANUAL_DEADBAND) else 0.0
            mov_manual = (pan_cmd != 0.0) or (tilt_cmd != 0.0)

            if not cab.link_ok:
                auto_lock_activo = False
                lock_bloqueado_por_override = True
                frames_sin_objetivo = 0
                pid_pan.reset()
                pid_tilt.reset()
                trama = nodo_can.detener_motores()
                estado_txt = "E-STOP (CABINA SIN ENLACE)"

            elif cab.e_stop:
                auto_lock_activo = False
                lock_bloqueado_por_override = True
                frames_sin_objetivo = 0
                pid_pan.reset()
                pid_tilt.reset()
                trama = nodo_can.detener_motores()
                estado_txt = "E-STOP (PARADA EMERGENCIA)"

            elif not cab.joy_ok:
                auto_lock_activo = False
                lock_bloqueado_por_override = True
                frames_sin_objetivo = 0
                pid_pan.reset()
                pid_tilt.reset()
                trama = nodo_can.detener_motores()
                estado_txt = "FAILSAFE (JOY ERR)"

            elif cab.override or mov_manual:
                # Prioridad absoluta al operador: cancela cualquier tracking autónomo
                if auto_lock_activo:
                    auto_lock_activo = False
                    frames_sin_objetivo = 0
                    pid_pan.reset()
                    pid_tilt.reset()
                lock_bloqueado_por_override = True

                if mov_manual:
                    vel_pan = sign_pan * pan_cmd * args.max_vel
                    vel_tilt = sign_tilt * tilt_cmd * args.max_vel
                    trama = nodo_can.enviar_velocidades(vel_pan, vel_tilt, armed=True)
                    estado_txt = "MANUAL (OVERRIDE)" if cab.override else "MANUAL (JOYSTICK)"
                else:
                    trama = nodo_can.detener_motores()
                    estado_txt = "OVERRIDE (LOCK CANCELADO)"

            else:
                # Joystick centrado, enlace OK, JOY OK, sin E-STOP ni OVERRIDE
                if not cab.lock_on:
                    lock_bloqueado_por_override = False
                    if auto_lock_activo:
                        auto_lock_activo = False
                        frames_sin_objetivo = 0
                        pid_pan.reset()
                        pid_tilt.reset()
                    trama = nodo_can.detener_motores()
                    estado_txt = "STANDBY (LISTO PARA LOCK)"

                elif lock_bloqueado_por_override:
                    auto_lock_activo = False
                    trama = nodo_can.detener_motores()
                    estado_txt = "STANDBY (PULSA Z PARA RESET)"

                else:
                    if not auto_lock_activo:
                        auto_lock_activo = True
                        frames_sin_objetivo = 0
                        pid_pan.reset()
                        pid_tilt.reset()

                    if objetivo is not None:
                        frames_sin_objetivo = 0
                        _, _, _, _, cx_obj, cy_obj, conf = objetivo
                        raw_err_x = cx_obj - cx_mira
                        raw_err_y = cy_obj - cy_mira
                        error_x = 0.0 if abs(raw_err_x) <= BORESIGHT_DEADBAND_PX else math.copysign(abs(raw_err_x) - BORESIGHT_DEADBAND_PX, raw_err_x)
                        error_y = 0.0 if abs(raw_err_y) <= BORESIGHT_DEADBAND_PX else math.copysign(abs(raw_err_y) - BORESIGHT_DEADBAND_PX, raw_err_y)
                        
                        vel_pan = sign_pan * pid_pan.calcular_velocidad(error_x)
                        vel_tilt = sign_tilt * pid_tilt.calcular_velocidad(error_y)
                        trama = nodo_can.enviar_velocidades(vel_pan, vel_tilt, armed=True)
                        estado_txt = f"AUTO-LOCKED (conf={conf:.2f})"
                    else:
                        frames_sin_objetivo += 1
                        trama = nodo_can.detener_motores()
                        if frames_sin_objetivo >= LOST_TARGET_MAX_FRAMES:
                            pid_pan.reset()
                            pid_tilt.reset()
                            estado_txt = "AUTO-LOCK (SIN OBJETIVO)"
                        else:
                            estado_txt = f"AUTO-COAST ({frames_sin_objetivo}/{LOST_TARGET_MAX_FRAMES})"

            dt_ciclo = max(1e-6, time.monotonic() - t_prev)
            fps_real = 1.0 / dt_ciclo
            t_prev = time.monotonic()

            lim_state = getattr(nodo_can, "last_limit_state", "")
            estado_clave = (
                cab.link_ok,
                cab.e_stop,
                cab.joy_ok,
                cab.override,
                mov_manual,
                cab.lock_on,
                auto_lock_activo,
                lock_bloqueado_por_override,
                cab.soft_arm,
                cab.zoom_cmd,
                cab.fire,
                lim_state,
            )

            # Imprime al instante ante cualquier cambio de estado o cada 25 cuadros
            if frame_idx % 25 == 0 or estado_clave != prev_estado_clave:
                prev_estado_clave = estado_clave
                can_txt = (
                    f"0x{trama.arbitration_id:X}:{trama.data.hex(' ')}"
                    if trama is not None
                    else "N/A"
                )
                zoom_txt = "+1" if cab.zoom_cmd > 0 else ("-1" if cab.zoom_cmd < 0 else "0")
                lim_txt = f" | LIM:{lim_state}" if lim_state else ""
                print(
                    f"[{estado_txt}] LINK:{'OK' if cab.link_ok else 'LOST'}({cab.age_ms:4.0f}ms) "
                    f"JOY:{'OK' if cab.joy_ok else 'ERR'}({cab.pan:+.2f},{cab.tilt:+.2f}) "
                    f"LOCK:{int(cab.lock_on)} OVR:{int(cab.override)} ESTOP:{int(cab.e_stop)} "
                    f"ARM:{int(cab.soft_arm)} Z:{zoom_txt} FIRE:{int(cab.fire)}{lim_txt} | "
                    f"FPS:{fps_real:4.1f} TRT:{latencia_trt_ms:5.2f}ms | "
                    f"Vel:({vel_pan:6.1f},{vel_tilt:6.1f}) | CAN {can_txt}"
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

                cv2.putText(frame, f"MODO: {estado_txt}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"CAB CAN 0x{args.cabin_id:03X}: {'OK' if cab.link_ok else 'LOST'} ({cab.age_ms:.0f}ms) | "
                    f"JOY: {'OK' if cab.joy_ok else 'ERR'} | OVR:{int(cab.override)} | "
                    f"ARM:{int(cab.soft_arm)} | Z:{cab.zoom_cmd:+d}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (0, 255, 0) if (cab.link_ok and not cab.e_stop) else (0, 0, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"FPS:{fps_real:.1f} | TRT:{latencia_trt_ms:.1f}ms | "
                    f"Joy:({cab.pan:+.2f},{cab.tilt:+.2f}) | CAN Vel:({vel_pan:5.1f},{vel_tilt:5.1f})",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                )
                if lim_state:
                    cv2.putText(
                        frame,
                        f"LIM/CL86H: {lim_state}",
                        (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        (0, 200, 255),
                        2,
                    )

                cv2.imshow("CIWS - Control Integrado (Vision + Cabina CAN + Control)", frame)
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
        print("[SAFE] Cabina CAN desconectada, motores en (0,0) y CAN cerrado.")


if __name__ == "__main__":
    main()
