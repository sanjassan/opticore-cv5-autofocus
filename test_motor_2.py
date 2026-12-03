from motor_api import MotorController

motor = MotorController("/dev/ttyACM0")
motor.connect()

motor.set_speed(500)
motor.forward()

motor.stop()
motor.disconnect()
