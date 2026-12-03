import Jetson.GPIO as GPIO
import time

# 1. 定義新的實體腳位 (BOARD Mode)
PUL_PIN = 13  # 脈衝控制 (接 PUL+)
DIR_PIN = 15  # 方向控制 (接 DIR+)

def setup():
    # 使用實體腳位編號
    GPIO.setmode(GPIO.BOARD)
    
    # 將 PUL 和 DIR 設為輸出模式，預設為低電位
    GPIO.setup(PUL_PIN, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(DIR_PIN, GPIO.OUT, initial=GPIO.LOW)
    print("✅ GPIO 初始化完成 (PUL: Pin 13, DIR: Pin 15)")

def step_motor(steps, delay, direction):
    """
    控制步進馬達發送脈衝
    """
    #  取代你原本的 step_motor 函式
    # 建立 PWM 物件，頻率 250Hz (約等於你原本 2ms + 2ms = 4ms 的週期)
    pwm = GPIO.PWM(PUL_PIN, 250) 

    # 啟動脈衝 (50% 佔空比)
    pwm.start(50)
    time.sleep(3)  # 讓它轉 3 秒
    pwm.stop()     # 停止發送脈衝

def main():
    try:
        setup()
        
        target_steps = 800
        speed_delay = 0.002  # 脈衝間隔 2 毫秒
        
        print("➡️ 準備正轉...")
        step_motor(target_steps, speed_delay, GPIO.HIGH)
        
        print("⏸️ 暫停 1 秒...")
        time.sleep(1)
        
        print("⬅️ 準備反轉...")
        step_motor(target_steps, speed_delay, GPIO.LOW)
        
        print("🎉 測試完成！")
        
    except KeyboardInterrupt:
        print("\n🛑 接收到中斷指令 (Ctrl+C)，停止測試。")
    finally:
        # 釋放 GPIO 資源
        GPIO.cleanup()
        print("🧹 GPIO 已安全釋放。")

if __name__ == '__main__':
    main()
