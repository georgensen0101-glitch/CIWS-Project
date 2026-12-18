import os
import time
import serial
import Jetson.GPIO as GPIO

# Detectar puerto UART del cabezal J12 (Pin 8 / Pin 10)
UART_PORT = "/dev/ttyTHS1" if os.path.exists("/dev/ttyTHS1") else "/dev/ttyTHS0"
UART_BAUD = 115200

PIN_ALM  = 11  # LOW = ALARMA!, HIGH = OK (lógica NO validada)
PIN_PEND = 15  # LOW = EN POSICION, HIGH = EN MOVIM.
PIN_PUL  = 29  # -> X1 del BMZ08TP -> Y1 (5V) -> PUL+
PIN_DIR  = 31  # -> X2 del BMZ08TP -> Y2 (5V) -> DIR+

# Trama SimpleBGC v1: CMD_BOARD_INFO ('V' = 0x56, len = 0)
CMD_BOARD_INFO = bytes([0x3E, 0x56, 0x00, 0x56, 0x00])

GPIO.setmode(GPIO.BOARD)
GPIO.setwarnings(False)
GPIO.setup(PIN_ALM,  GPIO.IN)
GPIO.setup(PIN_PEND, GPIO.IN)
GPIO.setup(PIN_PUL,  GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(PIN_DIR,  GPIO.OUT, initial=GPIO.LOW)

ser = None

def consultar_alexmos(puerto):
    puerto.reset_input_buffer()
    puerto.write(CMD_BOARD_INFO)
    time.sleep(0.08)
    data = puerto.read(puerto.in_waiting or 32)
    if len(data) > 0:
        print(f"[ALEXMOS OK] Respuesta UART recibida ({len(data)} bytes) en {UART_PORT}")
        return True
    else:
        print(f"[ALEXMOS] Sin respuesta en {UART_PORT} (revisar energía 12V, baudios o servicio serial)")
        return False

def mover_pasos(pasos, sentido, delay_s=0.0025):
    GPIO.output(PIN_DIR, GPIO.HIGH if sentido else GPIO.LOW)
    time.sleep(0.005)
    for i in range(pasos):
        if GPIO.input(PIN_ALM) == GPIO.LOW:
            print(f"[ALARMA] CL86H disparó ALM en paso {i}. Movimiento detenido.")
            return False
        GPIO.output(PIN_PUL, GPIO.HIGH)
        time.sleep(delay_s)
        GPIO.output(PIN_PUL, GPIO.LOW)
        time.sleep(delay_s)
    return True

try:
    ser = serial.Serial(UART_PORT, UART_BAUD, timeout=0.1)
    print(f"=== Ensayo directo Jetson + AlexMos ({UART_PORT}) + BMZ08TP + CL86H ===")
    consultar_alexmos(ser)

    for ciclo in range(2):
        print(f"Ciclo {ciclo+1}: Girando PAN sentido A (400 pasos)...")
        if not mover_pasos(400, True):
            break
        time.sleep(1.5)

        print(f"Ciclo {ciclo+1}: Regresando PAN sentido B (400 pasos)...")
        if not mover_pasos(400, False):
            break
        time.sleep(1.5)

    consultar_alexmos(ser)
    print("Prueba finalizada.")
except KeyboardInterrupt:
    print("\nDetenido por el usuario.")
finally:
    if ser and ser.is_open:
        ser.close()
    GPIO.output(PIN_PUL, GPIO.LOW)
    GPIO.output(PIN_DIR, GPIO.LOW)
    GPIO.cleanup()
