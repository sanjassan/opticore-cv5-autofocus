import serial.tools.list_ports as l
ports = [p for p in l.comports() if p.vid in (0x10C4, 0x1A86, 0x0403, 0x303A)]
print(ports[0].device if ports else "")
