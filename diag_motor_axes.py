from motor_api_V4 import MegaMotorController
import time


PORT = "auto"
BAUD = 115200


def try_axis(mc: MegaMotorController, axis: str, delay_us: int = 800, seconds: float = 1.0):
    print(f"\n=== 測試軸 {axis} ===")
    mc.set_speed(axis, delay_us)
    mc.forward(axis)
    time.sleep(seconds)
    mc.stop(axis)


def main():
    mc = MegaMotorController(PORT, BAUD)
    mc.connect()
    try:
        print("STATUS:", mc.status())
        for axis in ["V1", "V2", "V3"]:
            try:
                try_axis(mc, axis)
            except Exception as e:
                print(f"[{axis}] 失敗：{e}")
        print("\nSTATUS:", mc.status())
    finally:
        mc.disconnect()


if __name__ == "__main__":
    main()

