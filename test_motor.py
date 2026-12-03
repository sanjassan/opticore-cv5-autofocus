from motor_api import MultiMotorController
import time

mc = MultiMotorController("/dev/ttyACM0")
mc.connect()

mc.set_speed("H2", 400)
mc.forward("H2")


time.sleep(3)

mc.stop("H2")



print(mc.status())

mc.disconnect()
