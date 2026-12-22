import sys
import time
import Jetson.GPIO as GPIO

MODO_SECO = "--seco" in sys.argv

PIN_ALM  = 11  # HIGH = ALARMA! (o 48V OFF), LOW = OK (alm_active_high=True)
PIN_PEND = 15  # LOW = EN POSICION, HIGH = EN MOVIM.
PIN_PUL  = 29  # -> X1 del BMZ08TP -> Y1 (5V) -> PUL+
PIN_DIR  = 31  # -> X2 del BMZ08TP -> Y2 (5V) -> DIR+

GPIO.setmode(GPIO.BOARD)
GPIO.setwarnings(False)
GPIO.setup(PIN_ALM,  GPIO.IN)
GPIO.setup(PIN_PEND, GPIO.IN)
GPIO.setup(PIN_PUL,  GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(PIN_DIR,  GPIO.OUT, initial=GPIO.LOW)


def estado_pend():
    return "EN POSICION" if GPIO.input(PIN_PEND) == GPIO.LOW else "EN MOVIM."


def mover_pasos(pasos, sentido, delay_s=0.0025):
    GPIO.output(PIN_DIR, GPIO.HIGH if sentido else GPIO.LOW)
    time.sleep(0.005)

    for i in range(pasos):
        if (not MODO_SECO) and GPIO.input(PIN_ALM) == GPIO.HIGH:
            print(f"[ALARMA] CL86H disparo ALM en paso {i}. Movimiento detenido.")
            return False
        GPIO.output(PIN_PUL, GPIO.HIGH)
        time.sleep(delay_s)
        GPIO.output(PIN_PUL, GPIO.LOW)
        time.sleep(delay_s)
        if i == pasos // 2:
            print(f"   -> Mitad de recorrido | PEND: {estado_pend()}")
    return True


try:
    modo_txt = "EN SECO (ALM ignorado, 48V OFF)" if MODO_SECO else "REAL (ALM activo, 48V ON)"
    print(f"Iniciando prueba lenta PAN [{modo_txt}] (~200 Hz, 400 pasos = 90 deg). Ctrl+C para salir...")
    for ciclo in range(2):
        print(f"Ciclo {ciclo+1}: Girando sentido A (400 pasos)...")
        if not mover_pasos(400, True):
            break
        time.sleep(0.2)
        print(f"   -> En pausa A | PEND: {estado_pend()}")
        time.sleep(1.3)

        print(f"Ciclo {ciclo+1}: Regresando sentido B (400 pasos)...")
        if not mover_pasos(400, False):
            break
        time.sleep(0.2)
        print(f"   -> En pausa B | PEND: {estado_pend()}")
        time.sleep(1.3)
    print("Prueba finalizada.")
except KeyboardInterrupt:
    print("\nDetenido por el usuario.")
finally:
    GPIO.output(PIN_PUL, GPIO.LOW)
    GPIO.output(PIN_DIR, GPIO.LOW)
    GPIO.cleanup()
