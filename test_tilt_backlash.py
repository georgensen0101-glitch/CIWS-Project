import struct
import time
from kinematic_can_pid import KinematicCANNode


def esperar_y_leer(nodo, espera_s=0.8):
    """Detiene el motor y espera a que la mecánica y el filtro EMA se estabilicen."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < espera_s:
        nodo.enviar_velocidades(0.0, 0.0, armed=False)
        time.sleep(0.02)
    return nodo.obtener_angulos()["tilt_rel"]


def mover_por_tiempo(nodo, vel_tilt_dps, duracion_s, etiqueta):
    """Envía velocidad constante a TILT (50 Hz) durante duracion_s segundos."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < duracion_s:
        trama = nodo.enviar_velocidades(0.0, vel_tilt_dps, armed=True)
        ang = nodo.obtener_angulos()
        tilt_out = struct.unpack("<h", trama.data[2:4])[0] / 10.0
        print(
            f"\r[{etiqueta}] TILT:{ang['tilt_rel']:+6.2f} deg | "
            f"V_cmd:{tilt_out:+5.1f} deg/s | EST:{nodo.last_limit_state:<20}",
            end="",
            flush=True,
        )
        if "FAILSAFE" in nodo.last_limit_state:
            print("\n[ABORTADO] Se activó FAILSAFE durante el movimiento.")
            return False
        time.sleep(0.02)
    print()
    return True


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

        print(f"Cero de prueba fijado en TILT_abs = {nodo.tilt_zero_deg:.2f} deg")
        print("=== FASE 1: Validando descenso hasta -15.0 deg (LIM-TILT) ===")

        # Descenso suave (-3.5 deg/s, ~392 Hz, muy por debajo del tope de 600 Hz)
        t_inicio = time.monotonic()
        lim_alcanzado = False
        while time.monotonic() - t_inicio < 12.0:
            trama = nodo.enviar_velocidades(0.0, -3.5, armed=True)
            ang = nodo.obtener_angulos()
            tilt_out = struct.unpack("<h", trama.data[2:4])[0] / 10.0
            print(
                f"\r[FASE 1] TILT:{ang['tilt_rel']:+6.2f} deg | "
                f"V_cmd:{tilt_out:+5.1f} deg/s | EST:{nodo.last_limit_state:<20}",
                end="",
                flush=True,
            )
            if "FAILSAFE" in nodo.last_limit_state:
                print("\n[ABORTADO] FAILSAFE detectado.")
                return
            if "LIM-TILT" in nodo.last_limit_state and abs(tilt_out) < 0.05:
                lim_alcanzado = True
                break
            time.sleep(0.02)

        print()
        if not lim_alcanzado:
            print("[AVISO] No se alcanzó LIM-TILT en 12 s. Revisa cables o velocidad.")
            return

        p0 = esperar_y_leer(nodo, 0.8)
        print(f"[OK] LIM-TILT validado. Posición detenida P0 = {p0:+.2f} deg (engranajes cargados hacia ABAJO)")

        print("\n=== FASE 2: Medición de Backlash TILT (3.0 s a 2.0 deg/s = 6.00 deg teóricos) ===")

        # Tramo A: Cambio de sentido hacia ARRIBA (absorbe holgura + carga gravedad)
        if not mover_por_tiempo(nodo, +2.0, 3.0, "CAMBIO -> SUBIR"):
            return
        p1 = esperar_y_leer(nodo, 0.8)
        delta_rev_subir = p1 - p0

        # Tramo B: Mismo sentido hacia ARRIBA (sin holgura, dientes ya apoyados)
        if not mover_por_tiempo(nodo, +2.0, 3.0, "MISMO  -> SUBIR"):
            return
        p2 = esperar_y_leer(nodo, 0.8)
        delta_libre = p2 - p1

        # Tramo C: Cambio de sentido hacia ABAJO (verificación cruzada)
        if not mover_por_tiempo(nodo, -2.0, 3.0, "CAMBIO -> BAJAR"):
            return
        p3 = esperar_y_leer(nodo, 0.8)
        delta_rev_bajar = p2 - p3

        backlash_subir = max(0.0, delta_libre - delta_rev_subir)
        backlash_bajar = max(0.0, delta_libre - delta_rev_bajar)
        backlash_prom = (backlash_subir + backlash_bajar) / 2.0

        print("\n================ RESULTADOS TILT ================")
        print(f"P0 (tope ABAJO)           : {p0:+6.2f} deg")
        print(f"Recorrido SIN holgura     : {delta_libre:6.2f} deg  (teórico: 6.00 deg)")
        print(f"Recorrido cambio -> SUBIR : {delta_rev_subir:6.2f} deg  -> Backlash SUBIR: {backlash_subir:.2f} deg")
        print(f"Recorrido cambio -> BAJAR : {delta_rev_bajar:6.2f} deg  -> Backlash BAJAR: {backlash_bajar:.2f} deg")
        print(f"BACKLASH TOTAL PROMEDIO   : {backlash_prom:.2f} deg ({backlash_prom * 112.000:.0f} pasos de motor)")
        print("=================================================")

    except KeyboardInterrupt:
        print("\n[DETENIDO] Prueba cancelada por el usuario.")
    finally:
        nodo.cerrar()
        print("[SAFE] Motor detenido, GPIO liberados y bus CAN cerrado.")


if __name__ == "__main__":
    main()
