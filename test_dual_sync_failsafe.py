import struct
import time
from kinematic_can_pid import KinematicCANNode

KP_POS = 1.8
TOL_DEG = 0.40
VEL_MIN_DPS = 0.7
MAX_VEL_PAN = 5.0   # ~355 Hz en PAN (seguro bajo el limite de 600 Hz)
MAX_VEL_TILT = 3.5  # ~392 Hz en TILT (seguro bajo el limite de 600 Hz)


def calcular_vel_eje(error_deg, max_vel):
    if abs(error_deg) <= TOL_DEG:
        return 0.0
    vel = KP_POS * error_deg
    if abs(vel) < VEL_MIN_DPS:
        vel = VEL_MIN_DPS if vel > 0 else -VEL_MIN_DPS
    return max(-max_vel, min(max_vel, vel))


def mover_a_objetivo(nodo, target_pan, target_tilt, etiqueta, timeout_s=12.0):
    t0 = time.monotonic()
    en_objetivo_desde = None
    fallos_enlace = 0

    while time.monotonic() - t0 < timeout_s:
        ang = nodo.obtener_angulos()
        if not ang["link_ok"]:
            fallos_enlace += 1

        err_p = target_pan - ang["pan_rel"]
        err_t = target_tilt - ang["tilt_rel"]

        vp_cmd = calcular_vel_eje(err_p, MAX_VEL_PAN)
        vt_cmd = calcular_vel_eje(err_t, MAX_VEL_TILT)

        trama = nodo.enviar_velocidades(vp_cmd, vt_cmd, armed=True)
        drv = nodo.obtener_estado_drivers()
        p_out, t_out = struct.unpack("<hh", trama.data[:4])
        pp = "POS" if drv["pan_in_pos"] else "MOV"
        pt = "POS" if drv["tilt_in_pos"] else "MOV"

        print(
            f"\r[{etiqueta}] P:{ang['pan_rel']:+6.2f}/{target_pan:+5.1f} (V={p_out/10:+4.1f}) | "
            f"T:{ang['tilt_rel']:+6.2f}/{target_tilt:+5.1f} (V={t_out/10:+4.1f}) | "
            f"PEND:{pp}/{pt} | EST:{nodo.last_limit_state:<22}",
            end="",
            flush=True,
        )

        if "FAILSAFE" in nodo.last_limit_state:
            print(f"\n[ABORTADO] Failsafe inesperado en {etiqueta}: {nodo.last_limit_state}")
            return False, fallos_enlace

        if abs(err_p) <= TOL_DEG and abs(err_t) <= TOL_DEG:
            if en_objetivo_desde is None:
                en_objetivo_desde = time.monotonic()
            elif time.monotonic() - en_objetivo_desde >= 0.35:
                nodo.detener_motores()
                print()
                return True, fallos_enlace
        else:
            en_objetivo_desde = None

        time.sleep(0.02)

    nodo.detener_motores()
    print(f"\n[AVISO] Tiempo agotado en {etiqueta} (P={ang['pan_rel']:+.2f}, T={ang['tilt_rel']:+.2f})")
    return True, fallos_enlace


def probar_failsafe_eje(nodo, eje_esperado):
    pin_txt = "Pin 11 (ALM+ <-> ALM- en CL86H #1)" if eje_esperado == "PAN" else "Pin 13 (ALM+ <-> ALM- en CL86H #2)"
    print(f"\n--- Prueba FAILSAFE {eje_esperado}: puentea brevemente (~0.2 s) {pin_txt} ---")

    objetivo = 4.0
    t_cambio = time.monotonic()

    while True:
        # Oscilacion diagonal lenta (+/-4 deg) para verificar corte con ambos ejes en marcha
        if time.monotonic() - t_cambio >= 3.0:
            objetivo = -objetivo
            t_cambio = time.monotonic()

        ang = nodo.obtener_angulos()
        vp = calcular_vel_eje(objetivo - ang["pan_rel"], 2.5)
        vt = calcular_vel_eje(objetivo - ang["tilt_rel"], 2.0)

        trama = nodo.enviar_velocidades(vp, vt, armed=True)
        p_out, t_out = struct.unpack("<hh", trama.data[:4])
        flags = trama.data[4]

        print(
            f"\r[ESPERANDO ALM {eje_esperado}] P:{ang['pan_rel']:+6.2f} (V={p_out/10:+4.1f}) | "
            f"T:{ang['tilt_rel']:+6.2f} (V={t_out/10:+4.1f}) | EST:{nodo.last_limit_state:<22}",
            end="",
            flush=True,
        )

        if f"FAILSAFE: CL86H {eje_esperado}" in nodo.last_limit_state:
            corte_ok = (p_out == 0 and t_out == 0 and flags == 0)
            nodo.detener_motores()
            print(
                f"\n[OK] {nodo.last_limit_state} detectado -> "
                f"TX CAN forzado a (V_P={p_out/10:.1f}, V_T={t_out/10:.1f}, armed={bool(flags)}) "
                f"[{'CORTE VERIFICADO' if corte_ok else 'REVISAR CORTE'}]"
            )
            # Esperar a que se retire el puente para no rearmar con alarma activa
            while nodo.obtener_estado_drivers()["any_alarm"]:
                nodo.detener_motores()
                time.sleep(0.05)
            return corte_ok

        time.sleep(0.02)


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
            print("[ERROR] Sin señal de encoders AS5048A en can0.")
            return

        print(f"Cero fijado -> PAN_0={nodo.pan_zero_deg:.2f} deg | TILT_0={nodo.tilt_zero_deg:.2f} deg")
        print("\n=== FASE 1: Barrido simultaneo PAN + TILT en lazo cerrado (+/-10 deg / +/-8 deg) ===")

        ruta = [
            (+10.0, +8.0, "DIAG +P/+T"),
            (-10.0, -8.0, "DIAG -P/-T"),
            (0.0, 0.0, "RETORNO 0,0"),
        ]

        total_fallos_can = 0
        for tp, tt, nombre in ruta:
            ok, fallos = mover_a_objetivo(nodo, tp, tt, nombre)
            total_fallos_can += fallos
            if not ok:
                return
            time.sleep(0.5)

        ang_fin = nodo.obtener_angulos()
        print("\n--- RESUMEN FASE 1 ---")
        print(f"Error residual en (0,0) : PAN={ang_fin['pan_rel']:+.2f} deg | TILT={ang_fin['tilt_rel']:+.2f} deg")
        print(f"Cortes de enlace CAN    : {total_fallos_can}")
        print("----------------------")

        input("\nPresiona ENTER para iniciar FASE 2 (Failsafe Dual) o Ctrl+C para terminar aqui...")

        ok_pan = probar_failsafe_eje(nodo, "PAN")
        input("Puente retirado. Presiona ENTER para probar FAILSAFE TILT...")
        ok_tilt = probar_failsafe_eje(nodo, "TILT")

        print("\nRegresando ambos ejes al origen (0.0, 0.0)...")
        mover_a_objetivo(nodo, 0.0, 0.0, "CENTRO FIN")

        print("\n=========== RESUMEN FAILSAFE DUAL ===========")
        print(f"Failsafe CL86H PAN  (Pin 11): {'OK' if ok_pan else 'FALLO'}")
        print(f"Failsafe CL86H TILT (Pin 13): {'OK' if ok_tilt else 'FALLO'}")
        print("=============================================")

    except KeyboardInterrupt:
        print("\n[DETENIDO] Prueba cancelada por el usuario.")
    finally:
        nodo.cerrar()
        print("[SAFE] Motores detenidos, GPIO liberados y bus CAN cerrado.")


if __name__ == "__main__":
    main()
