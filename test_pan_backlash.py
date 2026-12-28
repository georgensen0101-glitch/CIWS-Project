import struct
import time
from kinematic_can_pid import KinematicCANNode


def esperar_y_leer(nodo, espera_s=0.8):
    """Detiene el motor y espera a que la mecánica y el filtro EMA se estabilicen."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < espera_s:
        nodo.enviar_velocidades(0.0, 0.0, armed=False)
        time.sleep(0.02)
    return nodo.obtener_angulos()["pan_rel"]


def mover_por_tiempo(nodo, vel_pan_dps, duracion_s, etiqueta):
    """Envía velocidad constante a 50 Hz durante duracion_s segundos."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < duracion_s:
        trama = nodo.enviar_velocidades(vel_pan_dps, 0.0, armed=True)
        ang = nodo.obtener_angulos()
        pan_out = struct.unpack("<h", trama.data[:2])[0] / 10.0
        print(
            f"\r[{etiqueta}] PAN:{ang['pan_rel']:+6.2f} deg | V_cmd:{pan_out:+5.1f} deg/s | EST:{nodo.last_limit_state:<18}",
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
    )

    try:
        if not nodo.calibrar_cero_actual(timeout_s=1.5):
            print("[ERROR] No hay señal de encoders en can0.")
            return

        print(f"Cero de prueba fijado en PAN_abs = {nodo.pan_zero_deg:.2f} deg")
        print("=== FASE 1: Validando giro a la IZQUIERDA hasta -15.0 deg (LIM-PAN) ===")

        t_inicio = time.monotonic()
        lim_alcanzado = False
        while time.monotonic() - t_inicio < 10.0:
            trama = nodo.enviar_velocidades(-5.0, 0.0, armed=True)
            ang = nodo.obtener_angulos()
            pan_out = struct.unpack("<h", trama.data[:2])[0] / 10.0
            print(
                f"\r[FASE 1] PAN:{ang['pan_rel']:+6.2f} deg | V_cmd:{pan_out:+5.1f} deg/s | EST:{nodo.last_limit_state:<18}",
                end="",
                flush=True,
            )
            if "FAILSAFE" in nodo.last_limit_state:
                print("\n[ABORTADO] FAILSAFE detectado.")
                return
            if "LIM-PAN" in nodo.last_limit_state and abs(pan_out) < 0.05:
                lim_alcanzado = True
                break
            time.sleep(0.02)

        print()
        if not lim_alcanzado:
            print("[AVISO] No se alcanzó LIM-PAN en 10 s. Revisa cables o velocidad.")
            return

        p0 = esperar_y_leer(nodo, 0.8)
        print(f"[OK] LIM-PAN validado. Posición detenida P0 = {p0:+.2f} deg (engranajes cargados a IZQ)")

        print("\n=== FASE 2: Medición de Backlash (tramos de 3.0 s a 2.0 deg/s = 6.00 deg teóricos) ===")

        if not mover_por_tiempo(nodo, +2.0, 3.0, "CAMBIO -> DER"):
            return
        p1 = esperar_y_leer(nodo, 0.8)
        delta_rev_der = p1 - p0

        if not mover_por_tiempo(nodo, +2.0, 3.0, "MISMO  -> DER"):
            return
        p2 = esperar_y_leer(nodo, 0.8)
        delta_libre = p2 - p1

        if not mover_por_tiempo(nodo, -2.0, 3.0, "CAMBIO -> IZQ"):
            return
        p3 = esperar_y_leer(nodo, 0.8)
        delta_rev_izq = p2 - p3

        backlash_der = max(0.0, delta_libre - delta_rev_der)
        backlash_izq = max(0.0, delta_libre - delta_rev_izq)
        backlash_prom = (backlash_der + backlash_izq) / 2.0

        print("\n================ RESULTADOS PAN ================")
        print(f"P0 (tope IZQ)            : {p0:+6.2f} deg")
        print(f"Recorrido SIN holgura    : {delta_libre:6.2f} deg  (teórico: 6.00 deg)")
        print(f"Recorrido cambio -> DER  : {delta_rev_der:6.2f} deg  -> Backlash DER: {backlash_der:.2f} deg")
        print(f"Recorrido cambio -> IZQ  : {delta_rev_izq:6.2f} deg  -> Backlash IZQ: {backlash_izq:.2f} deg")
        print(f"BACKLASH TOTAL PROMEDIO  : {backlash_prom:.2f} deg ({backlash_prom * 71.111:.0f} pasos de motor)")
        print("================================================")

    except KeyboardInterrupt:
        print("\n[DETENIDO] Prueba cancelada por el usuario.")
    finally:
        nodo.cerrar()
        print("[SAFE] Motor detenido y bus CAN cerrado.")


if __name__ == "__main__":
    main()
