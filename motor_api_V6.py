from mega_controller import MegaController
import time


mega = MegaController("auto")


def on_event(event):
    print("EVENT =", event)

    if event["type"] == "LIMIT":
        print("限位觸發:", event["pin"], event["axis"])

    elif event["type"] == "ERROR":
        print("Arduino 錯誤:", event["message"])

    elif event["type"] == "DONE":
        print("馬達完成:", event["axis"])


mega.add_event_callback(on_event)

mega.status()

# A5 必須在 REMOTE，除了 STATUS / STOPALL 以外才會接受
mega.speed("V1", 300)
mega.forward("V1")

time.sleep(2)

mega.stop("V1")

mega.step("V4", 1000)

time.sleep(5)

mega.stop_all()

mega.close()