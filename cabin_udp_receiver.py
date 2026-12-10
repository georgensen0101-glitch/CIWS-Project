import argparse
import json
import socket
import struct
import threading
import time


class CabinUDPReceiver:
    """
    Receptor UDP asíncrono para la consola Waveshare ESP32-S3.
    Trama binaria esperada (8 bytes, little-endian '<hhBBBB'):
      - Bytes 0-1: joy_x (int16, rango -1000 a +1000, 0 = reposo)
      - Bytes 2-3: joy_y (int16, rango -1000 a +1000, 0 = reposo)
      - Byte  4:   flags (bit 0: Lock-On MS4, bit 1: Master Arm, bit 2: E-Stop)
      - Byte  5:   seq   (contador 0-255)
      - Bytes 6-7: reservado (0x00, 0x00)
    """

    PACKET_FORMAT = "<hhBBBB"
    PACKET_SIZE = struct.calcsize(PACKET_FORMAT)

    def __init__(
        self,
        host="0.0.0.0",
        port=5005,
        deadzone=60,
        max_manual_vel=800.0,
        expo=0.45,
        watchdog_timeout=0.25,
    ):
        self.host = host
        self.port = port
        self.deadzone = deadzone
        self.max_manual_vel = max_manual_vel
        self.expo = expo
        self.watchdog_timeout = watchdog_timeout

        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._sock = None

        # Estado interno actualizado por el hilo UDP
        self._joy_x = 0
        self._joy_y = 0
        self._lock_btn_pressed = False
        self._prev_lock_btn = False
        self._lock_trigger_event = False
        self._master_arm = False
        self._e_stop = False
        self._last_packet_time = 0.0
        self._packets_received = 0

    def start(self):
        if self._running:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.1)

        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=0.5)

    def _aplicar_curva_expo(self, valor_raw):
        """Aplica zona muerta y curva exponencial para precisión fina con zoom."""
        if abs(valor_raw) <= self.deadzone:
            return 0.0

        signo = 1.0 if valor_raw > 0 else -1.0
        # Normalizar recorrido útil fuera de la zona muerta al rango [0.0, 1.0]
        norm = (abs(valor_raw) - self.deadzone) / (1000.0 - self.deadzone)
        norm = max(0.0, min(1.0, norm))

        # Mezcla lineal + cúbica (Expo)
        curva = (1.0 - self.expo) * norm + self.expo * (norm ** 3)
        return signo * curva * self.max_manual_vel

    def _procesar_paquete(self, data):
        joy_x, joy_y, flags = 0, 0, 0

        if len(data) == self.PACKET_SIZE:
            joy_x, joy_y, flags, _seq, _r1, _r2 = struct.unpack(self.PACKET_FORMAT, data)
        else:
            # Soporte alternativo en JSON para pruebas rápidas desde terminal/PC
            texto = data.decode("utf-8", errors="ignore").strip()
            if not texto.startswith("{"):
                return
            obj = json.loads(texto)
            joy_x = int(obj.get("x", 0))
            joy_y = int(obj.get("y", 0))
            if obj.get("lock", False):
                flags |= 0x01
            if obj.get("arm", False):
                flags |= 0x02
            if obj.get("estop", False):
                flags |= 0x04

        joy_x = max(-1000, min(1000, joy_x))
        joy_y = max(-1000, min(1000, joy_y))
        lock_now = bool(flags & 0x01)
        master_arm = bool(flags & 0x02)
        e_stop = bool(flags & 0x04)

        with self._lock:
            self._joy_x = joy_x
            self._joy_y = joy_y
            self._lock_btn_pressed = lock_now
            # Detectar flanco de subida (pulsación única del botón Lock-on)
            if lock_now and not self._prev_lock_btn:
                self._lock_trigger_event = True
            self._prev_lock_btn = lock_now
            self._master_arm = master_arm
            self._e_stop = e_stop
            self._last_packet_time = time.monotonic()
            self._packets_received += 1

    def _listen_loop(self):
        while self._running:
            try:
                data, _addr = self._sock.recvfrom(256)
                self._procesar_paquete(data)
            except socket.timeout:
                continue
            except OSError:
                break
            except (ValueError, json.JSONDecodeError, struct.error):
                continue

    def obtener_estado(self):
        """
        Devuelve una instantánea segura para el bucle principal de control:
          - enlace_activo (bool): True si llegaron paquetes dentro del watchdog
          - override_manual (bool): True si el joystick salió de la zona muerta
          - vel_pan (float): velocidad manual calculada en X
          - vel_tilt (float): velocidad manual calculada en Y
          - lock_trigger (bool): True una sola vez al pulsar Lock-on
          - master_arm (bool): estado de la llave de armado
          - e_stop (bool): parada de emergencia activa
        """
        ahora = time.monotonic()
        with self._lock:
            enlace_activo = (ahora - self._last_packet_time) <= self.watchdog_timeout
            lock_trigger = self._lock_trigger_event
            self._lock_trigger_event = False

            if not enlace_activo:
                return {
                    "enlace_activo": False,
                    "override_manual": False,
                    "vel_pan": 0.0,
                    "vel_tilt": 0.0,
                    "lock_trigger": False,
                    "master_arm": False,
                    "e_stop": False,
                }

            override_manual = (abs(self._joy_x) > self.deadzone) or (abs(self._joy_y) > self.deadzone)
            vel_pan = self._aplicar_curva_expo(self._joy_x)
            vel_tilt = self._aplicar_curva_expo(self._joy_y)

            return {
                "enlace_activo": True,
                "override_manual": override_manual,
                "vel_pan": vel_pan,
                "vel_tilt": vel_tilt,
                "lock_trigger": lock_trigger,
                "master_arm": self._master_arm,
                "e_stop": self._e_stop,
            }


def ejecutar_simulador_esp32(dest_ip="127.0.0.1", port=5005):
    """Emula tramas UDP de la pantalla Waveshare ESP32-S3 a 50 Hz para pruebas en banco."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    seq = 0
    print(f"[SIM-ESP32] Enviando telemetría UDP a {dest_ip}:{port} (50 Hz)...")
    try:
        for step in range(400):
            # 0-2s: Joystick en reposo -> pulsa Lock-On en step 50
            # 2-5s: Operador mueve joystick en X -> activa Fly-By-Wire Override
            # 5-8s: Suelta joystick -> vuelve a reposo -> pulsa Lock-On en step 300
            if step < 100:
                jx, jy = 0, 0
                flags = 0x01 if step == 50 else 0x00
            elif step < 250:
                jx = int(650 * ((step - 100) / 150.0))
                jy = -220
                flags = 0x02  # Master Arm activo
            else:
                jx, jy = 0, 0
                flags = 0x01 if step == 300 else 0x02

            pkt = struct.pack("<hhBBBB", jx, jy, flags, seq & 0xFF, 0, 0)
            sock.sendto(pkt, (dest_ip, port))
            seq += 1
            time.sleep(0.02)
    finally:
        sock.close()
        print("[SIM-ESP32] Simulación finalizada.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hilo UDP de Cabina CIWS")
    parser.add_argument("--port", type=int, default=5005, help="Puerto UDP local (default: 5005)")
    parser.add_argument("--sim-esp32", action="store_true", help="Ejecuta prueba automática loopback")
    args = parser.parse_args()

    receptor = CabinUDPReceiver(port=args.port)
    receptor.start()
    print(f"[UDP] Escuchando cabina en puerto {args.port}...")

    if args.sim_esp32:
        threading.Thread(target=ejecutar_simulador_esp32, args=("127.0.0.1", args.port), daemon=True).start()

    try:
        for _ in range(85):
            est = receptor.obtener_estado()
            print(
                f"Link={est['enlace_activo']} | Override={est['override_manual']} | "
                f"VelManual=({est['vel_pan']:6.1f}, {est['vel_tilt']:6.1f}) | "
                f"LockTrig={est['lock_trigger']} | Arm={est['master_arm']}"
            )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        receptor.stop()
        print("[UDP] Receptor cerrado.")
