"""Tabletop monitor. Serial mode is opt-in. Demo never opens a port."""
import argparse
from collections import deque
from bisect import bisect_right
import math
import threading
import time

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template
from forecast import slope, projections, eta_hours
from train_model import BUNDLE, FEATURES
from reanalyse import NAMES

STAGES = (65, 89, 120)


def parse(line):
    values = [float(v) for v in line.strip().split(',')]
    if len(values) != 9 or not all(map(math.isfinite, values)):
        raise ValueError("Expected nine finite fields")
    h, rain, _, temp, humidity, flow, turb, soil, pressure = values
    if not (0 <= h <= 16 and rain in (0,1) and 0 <= humidity <= 100
            and 0 <= soil <= 1023 and 0 <= turb <= 3000 and flow >= 0
            and 300 <= pressure <= 1100 and -40 <= temp <= 85):
        raise ValueError("Invalid bench data; verify sensor and reference height")
    return [h,rain,temp,humidity,flow,turb,soil,pressure]


class Monitor:
    def __init__(self, model):
        self.model = model
        self.history = deque(maxlen=256)
        self.previous = None

    def process(self, line, now):
        x = parse(line)
        if self.history and now <= self.history[-1][0]:
            raise ValueError("Non-increasing time")
        if self.history and now-self.history[-1][0] > 5:
            self.history.clear()
            self.previous = None
        self.history.append((now,x[0]))
        old = self.previous
        self.previous = x
        rate = slope(list(self.history))
        output = dict(features=dict(zip(FEATURES,x)), label="Collecting samples",
                      rate=rate, projections=projections(x[0],rate),
                      eta={str(s):eta_hours(x[0],rate,s) for s in STAGES}, code=None)
        if old is not None:
            row = x + [x[0]-old[0],x[4]-old[4]]
            label = int(self.model.predict(pd.DataFrame([row],columns=FEATURES))[0])
            output.update(features=dict(zip(FEATURES,row)), label=NAMES[label],
                          code=max(label,bisect_right(STAGES,x[0])))
        return output


def demo_line(t):
    return f"{8+3*math.sin(t/12):.3f},1,0,22,75,10,30,400,995"


def create_app(state):
    web = Flask(__name__)

    @web.route("/")
    def home():
        return render_template("dashboard.html")

    @web.route("/data")
    def data():
        current = state["current"]
        if "received" in current and time.monotonic()-current["received"] > 5:
            return jsonify(source=state["source"], error="Data stale; check the connection")
        return jsonify(source=state["source"], **current)
    return web

def collect(state, monitor, port=None, send=False):
    start = time.monotonic()
    while True:
        try:
            if port is None:
                line = demo_line(time.monotonic()-start)
            else:
                line = port.readline().decode("ascii").strip()
                if not line:
                    state["current"] = {"error":"No serial sample"}
                    continue
            now = time.monotonic()
            result = monitor.process(line, now)
            if port is not None and send and result["code"] is not None:
                port.write(f"{result['code']}\n".encode("ascii"))
            state["current"] = dict(received=now, **result)
        except ValueError as exc:
            state["current"] = {"error":str(exc)}
        except OSError as exc:
            state["current"] = {"error":f"Serial error: {exc}. Restart after reconnecting."}
            return
        if port is None:
            time.sleep(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--serial",help="Read the nine-field bench protocol at 9600 baud")
    cli.add_argument("--send-bench-code",action="store_true",help="Return model codes to tabletop Arduino")
    cli.add_argument("--port",type=int,default=5000)
    args = cli.parse_args()
    if args.send_bench_code and not args.serial:
        cli.error("--send-bench-code requires --serial")
    if not BUNDLE.exists():
        cli.error("Run python train_model.py first")
    monitor = Monitor(joblib.load(BUNDLE))
    port = None
    if args.serial:
        import serial
        port = serial.Serial(args.serial,9600,timeout=3,write_timeout=1)
    source = ("Tabletop serial · " + ("feedback enabled" if args.send_bench_code else "read only")
              if port else "Software demo · simulated inputs")
    state = {"source":source,"current":{"error":"Waiting for data"}}
    threading.Thread(target=collect,args=(state, monitor, port, args.send_bench_code),daemon=True).start()
    create_app(state).run(host="127.0.0.1",port=args.port,use_reloader=False)
