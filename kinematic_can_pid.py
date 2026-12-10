import struct
import time
import can


class PIDController:
    """Controlador PID discreto con anti-windup y saturación de velocidad."""

    def __init__(self, kp, ki, kd, max_vel=1000.0, integral_limit=500.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_vel = max_vel
        self.integral_limit = integral_limit
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.monotonic()

    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.monotonic()

    def calcular_velocidad(self, error):
        tiempo_actual = time.monotonic()
        dt = tiempo_actual - self.prev_time
        if dt <= 0.0:
            dt = 0.01

        # Término integral con anti-windup
        self.integral += error * dt
        self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))

        # Término derivativo
        derivativo = (error - self.prev_error) / dt

        # Salida PID saturada a velocidad segura para NEMA 34
        salida_velocidad = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivativo)
        salida_velocidad = max(-self.max_vel, min(self.max_vel, salida_velocidad))

        self.prev_error = error
        self.prev_time = tiempo_actual
        return salida_velocidad


class KinematicCANNode:
    """Gestor de interfaz SocketCAN hacia BaseCam SimpleBGC 32-bit Extended."""

    # ID estándar de comando cinemático (ajustable según nodo en SimpleBGC GUI)
    CAN_ID_CMD_VELOCITY = 0x141

    def __init__(self, channel="can0", bitrate=500000):
        self.channel = channel
        self.seq = 0
        self.bus = can.interface.Bus(channel=channel, interface="socketcan", bitrate=bitrate)

    def enviar_velocidades(self, vel_pan, vel_tilt, armed=False):
        """
        Empaqueta velocidades (int16 con signo) en una trama CAN de 8 bytes:
        Bytes 0-1: vel_pan  (int16 little-endian, unid. 0.1 deg/s o pasos/s)
        Bytes 2-3: vel_tilt (int16 little-endian)
        Byte  4:   estado   (0x01 = tracking activo, 0x00 = standby)
        Byte  5:   secuencia (0-255 para detección de pérdida de paquetes)
        Bytes 6-7: reservado (0x00, 0x00)
        """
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
        """Envía orden inmediata de velocidad cero (frenado activo)."""
        return self.enviar_velocidades(0.0, 0.0, armed=False)

    def cerrar(self):
        self.detener_motores()
        self.bus.shutdown()


if __name__ == "__main__":
    pid_pan = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)
    pid_tilt = PIDController(kp=0.5, ki=0.01, kd=0.1, max_vel=800.0)
    nodo_can = KinematicCANNode(channel="can0")

    print("Iniciando prueba de lazo PID -> CAN Bus (100 Hz) durante 3 segundos...")
    try:
        for paso in range(300):
            # Simula un objetivo desplazado 120 px en X y -60 px en Y que converge al centro
            factor = max(0.0, 1.0 - (paso / 200.0))
            error_x = 120.0 * factor
            error_y = -60.0 * factor

            v_pan = pid_pan.calcular_velocidad(error_x)
            v_tilt = pid_tilt.calcular_velocidad(error_y)
            trama = nodo_can.enviar_velocidades(v_pan, v_tilt, armed=True)

            if paso % 50 == 0:
                print(
                    f"[{paso:03d}] Err=({error_x:6.1f}, {error_y:6.1f}) px -> "
                    f"Vel=({v_pan:6.1f}, {v_tilt:6.1f}) | CAN ID 0x{trama.arbitration_id:X}: {trama.data.hex(' ')}"
                )
            time.sleep(0.01)  # 100 Hz
    finally:
        nodo_can.cerrar()
        print("Prueba finalizada. Orden de parada (0, 0) enviada y bus cerrado.")
