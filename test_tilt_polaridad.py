import struct
import time
from kinematic_can_pid import KinematicCANNode


def main():
    nodo = KinematicCANNode(
        channel="can0",
        pan_limits=(-15.0, 15.0),
        tilt_limits=(-15.0, 15.0),
        require_encoders=True,
        enable_cl86h_alarms=True,
    )

    try:
        if not nodo.calibrar_cero_actual(timeout_s=1.5):
            print("[ERROR] No hay señal de encoders en can0.")
            return

        print(f"Cero TILT fijado en TILT_abs = {nodo.tilt_zero_deg:.2f} deg")
        print("Moviendo SOLO TILT a +2.5 deg/s (tope +15.0 deg). Ctrl+C para detener...")

        while True:
            trama = nodo.enviar_velocidades(0.0, 2.5, armed=True)
            ang = nodo.obtener_angulos()
            drv = nodo.obtener_estado_drivers()
            _, vt = struct.unpack("<hh", trama.data[:4])
            pend_t = "POS" if drv["tilt_in_pos"] else "MOV"

            print(
                f"\rTILT:{ang['tilt_rel']:+6.2f} deg (V={vt/10.0:+5.1f}) | "
                f"PEND_T:{pend_t} | EST:{nodo.last_limit_state:<20}",
                end="",
                flush=True,
            )
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n[DETENIDO] Prueba cancelada por el usuario.")
    finally:
        nodo.cerrar()
        print("[SAFE] Motor detenido, GPIO liberados y bus CAN cerrado.")


if __name__ == "__main__":
    main()
