import struct
import time
import can
from can_encoder_reader import CANEncoderReader
from cl86h_monitor import CL86HMonitor


def angulo_relativo(actual_deg: float, cero_deg: float) -> float:
    """Convierte un angulo absoluto (0..360) a relativo (-180..+180) respecto a cero_deg."""
    return (actual_deg - cero_deg + 180.0) % 360.0 - 180.0


class PIDController:
    """Controlador PID discreto con anti-windup y saturacion de velocidad."""

    def __init__(self, kp, ki, kd, max_vel=1000.0, integral_limit=500.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_vel = max_vel
        self.integral_limit = integral_limit
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = time.monotonic()

    def reset(self):
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = time.monotonic()

    def calcular_velocidad(self, error):
        tiempo_actual = time.monotonic()
        dt = tiempo_actual - self.prev_time

        # Primer ciclo tras crear o reset(): evita el pico derivativo y un dt casi nulo
        if self.prev_error is None:
            self.prev_error = error
            self.prev_time = tiempo_actual
            salida_velocidad = self.kp * error
            return max(-self.max_vel, min(self.max_vel, salida_velocidad))

        if dt <= 1e-4:
            dt = 0.01

        self.integral += error * dt
        self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))

        derivativo = (error - self.prev_error) / dt

        salida_velocidad = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivativo)
        salida_velocidad = max(-self.max_vel, min(self.max_vel, salida_velocidad))

        self.prev_error = error
        self.prev_time = tiempo_actual
        return salida_velocidad

class KinematicCANNode:
    """Gestor SocketCAN (TX 0x141 + RX encoders 0x101/0x103 + Alarmas CL86H)."""

    CAN_ID_CMD_VELOCITY = 0x141

    def __init__(
        self,
        channel="can0",
        bitrate=500000,
        pan_limits=(-170.0, 170.0),
        tilt_limits=(-15.0, 75.0),
        pan_zero_deg=None,
        tilt_zero_deg=None,
        require_encoders=False,
        enable_cl86h_alarms=False,
    ):
        self.channel = channel
        self.seq = 0
        self.pan_min, self.pan_max = pan_limits
        self.tilt_min, self.tilt_max = tilt_limits
        self.pan_zero_deg = pan_zero_deg
        self.tilt_zero_deg = tilt_zero_deg
        self.require_encoders = require_encoders
        self.last_limit_state = "OK"

        # Socket TX hacia BaseCam SimpleBGC (AlexMos)
        self.bus = can.interface.Bus(channel=channel, interface="socketcan", bitrate=bitrate)

        # Hilo RX para encoders AS5048A (0x101 Pan, 0x103 Tilt)
        self.encoders = CANEncoderReader(channel=channel, alpha=0.35, deadband_deg=0.08)
        self.encoders.start()

        # Monitor hardware de alarmas CL86H (Pin 11 ALM+, Pin 15 PEND+, Pin 13 ALM+, Pin 16 PEND+, logica active-low)
        self.cl86h = None
        if enable_cl86h_alarms:
            self.cl86h = CL86HMonitor(
                pan_alm_pin=11, 
                pan_pend_pin=15, 
                tilt_alm_pin=13, 
                tilt_pend_pin=16, 
                alm_active_high=False,
            )
            self.cl86h.start()

    def calibrar_cero_actual(self, timeout_s=1.0):
        t0 = time.monotonic()
        while (time.monotonic() - t0) < timeout_s:
            st = self.encoders.get_state()
            if st["link_ok"]:
                self.pan_zero_deg = st["pan_deg"]
                self.tilt_zero_deg = st["tilt_deg"]
                return True
            time.sleep(0.02)
        return False

    def obtener_angulos(self):
        st = self.encoders.get_state()
        if st["link_ok"]:
            if self.pan_zero_deg is None:
                self.pan_zero_deg = st["pan_deg"]
            if self.tilt_zero_deg is None:
                self.tilt_zero_deg = st["tilt_deg"]

        pan_rel = (
            angulo_relativo(st["pan_deg"], self.pan_zero_deg)
            if self.pan_zero_deg is not None
            else 0.0
        )
        tilt_rel = (
            angulo_relativo(st["tilt_deg"], self.tilt_zero_deg)
            if self.tilt_zero_deg is not None
            else 0.0
        )

        return {
            "pan_abs": st["pan_deg"],
            "tilt_abs": st["tilt_deg"],
            "pan_rel": pan_rel,
            "tilt_rel": tilt_rel,
            "link_ok": st["link_ok"],
        }

    def obtener_estado_drivers(self):
        if self.cl86h is None:
            return {"pan_alarm": False, "pan_in_pos": False, "tilt_alarm": False, "tilt_in_pos": False, "any_alarm": False}
        return self.cl86h.get_status()

    def _aplicar_limites(self, vel_pan, vel_tilt, armed):
        # 1. Prioridad maxima: Alarma hardware del driver CL86H
        drv = self.obtener_estado_drivers()
        if drv["any_alarm"]:
            eje = "PAN" if drv["pan_alarm"] else "TILT"
            self.last_limit_state = f"FAILSAFE: CL86H {eje}"
            return 0.0, 0.0, False, None

        # 2. Enlace de encoders AS5048A
        ang = self.obtener_angulos()
        motivos = []

        if not ang["link_ok"]:
            if self.require_encoders:
                self.last_limit_state = "FAILSAFE: SIN ENCODERS"
                return 0.0, 0.0, False, ang
            self.last_limit_state = "SIN ENCODERS (BYPASS)"
            return vel_pan, vel_tilt, armed, ang

        # 3. Proteccion por limites angulares de software
        if ang["pan_rel"] >= self.pan_max and vel_pan > 0.0:
            vel_pan = 0.0
            motivos.append("LIM+PAN")
        elif ang["pan_rel"] <= self.pan_min and vel_pan < 0.0:
            vel_pan = 0.0
            motivos.append("LIM-PAN")

        if ang["tilt_rel"] >= self.tilt_max and vel_tilt > 0.0:
            vel_tilt = 0.0
            motivos.append("LIM+TILT")
        elif ang["tilt_rel"] <= self.tilt_min and vel_tilt < 0.0:
            vel_tilt = 0.0
            motivos.append("LIM-TILT")

        self.last_limit_state = "+".join(motivos) if motivos else "OK"
        return vel_pan, vel_tilt, armed, ang

    def enviar_velocidades(self, vel_pan, vel_tilt, armed=False):
        vel_pan, vel_tilt, armed, _ = self._aplicar_limites(vel_pan, vel_tilt, armed)

        pan_int = int(max(-32767, min(32767, round(vel_pan * 10))))
        tilt_int = int(max(-32767, min(32767, round(vel_tilt * 10))))
        flags = 0x01 if armed else 0x00
        self.seq = (self.seq + 1) & 0xFF

        payload = struct.pack("<hhBBBB", pan_int, tilt_int, flags, self.seq, 0x00, 0x00)
        msg = can.Message(
            arbitration_id=self.CAN_ID_CMD_VELOCITY,
            data=payload,
            is_extended_id=False,
        )
        self.bus.send(msg)
        return msg

    def detener_motores(self):
        return self.enviar_velocidades(0.0, 0.0, armed=False)

    def cerrar(self):
        self.detener_motores()
        self.encoders.stop()
        if self.cl86h is not None:
            self.cl86h.stop()
        self.bus.shutdown()


if __name__ == "__main__":
    pid_pan = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)
    pid_tilt = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)
    nodo = KinematicCANNode(
        channel="can0",
        pan_limits=(-15.0, 15.0),
        tilt_limits=(-15.0, 15.0),
        require_encoders=True,
        enable_cl86h_alarms=True,
    )

    if nodo.calibrar_cero_actual(timeout_s=1.5):
        print(
            f"Cero calibrado -> PAN_0={nodo.pan_zero_deg:.2f} deg | "
            f"TILT_0={nodo.tilt_zero_deg:.2f} deg"
        )

    print("Probando Encoders + Soft Limits (+/-15 deg) + Alarmas CL86H (PAN 11/15 | TILT 13/16)...")
    try:
        while True:
            v_pan_cmd = pid_pan.calcular_velocidad(40.0)
            v_tilt_cmd = pid_tilt.calcular_velocidad(40.0)

            trama = nodo.enviar_velocidades(v_pan_cmd, v_tilt_cmd, armed=True)
            ang = nodo.obtener_angulos()
            drv = nodo.obtener_estado_drivers()
            pan_out, tilt_out = struct.unpack("<hh", trama.data[:4])
            pend_pan = "POS" if drv["pan_in_pos"] else "MOV"
            pend_tilt = "POS" if drv["tilt_in_pos"] else "MOV"

            print(
                f"\rPAN:{ang['pan_rel']:+6.2f} (V={pan_out/10.0:+5.1f}) | "
                f"TILT:{ang['tilt_rel']:+6.2f} (V={tilt_out/10.0:+5.1f}) | "
                f"PEND(P/T):{pend_pan}/{pend_tilt} | EST:{nodo.last_limit_state:<22}",
                end="",
                flush=True,
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nDeteniendo prueba...")
    finally:
        nodo.cerrar()
        print("[SAFE] Orden (0, 0) enviada, GPIO liberados y bus CAN cerrado.")
