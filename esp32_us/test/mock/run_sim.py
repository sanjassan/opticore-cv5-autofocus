# Creates a pty pair: firmware sim runs on one side, prints the path for the client side.
import os, pty, subprocess, sys, tty, time
m, s = pty.openpty()
tty.setraw(s)
path = os.ttyname(s)
# firmware gets its own pty; relay bytes between the two masters
fm, fs = pty.openpty(); tty.setraw(fs)
p = subprocess.Popen(["/tmp/fw_sim"], stdin=fs, stdout=fs, stderr=subprocess.DEVNULL)
open("/tmp/sim_port.txt", "w").write(path)
import select
while True:
    r, _, _ = select.select([m, fm], [], [], 0.5)
    if m in r:
        d = os.read(m, 4096); os.write(fm, d)
    if fm in r:
        d = os.read(fm, 4096); os.write(m, d)
        open("/tmp/sim_rx.log", "ab").write(d)
