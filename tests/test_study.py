import unittest
import math
import time
import joblib
from train_model import BUNDLE
from app import Monitor, parse, create_app, demo_line
from forecast import slope, eta_hours
from experiments.routing import route
from experiments.stage_sensitivity import crossing


class Study(unittest.TestCase):
    def test_acceleration(self):
        self.assertAlmostEqual(crossing(0),11.8)
        self.assertAlmostEqual(crossing(.8),3.6994,places=4)

    def test_routing(self):
        for dt in (2,.5):
            rows=list(route(dt))
            self.assertAlmostEqual(sum(r[3]-100 for r in rows)*dt,2400,places=5)
            if dt==2:
                peak=max(rows,key=lambda r:r[3])
                self.assertEqual(peak[1],8)
                self.assertAlmostEqual(peak[3],390.7,places=1)
            else:
                self.assertAlmostEqual(rows[1][3],95.1,places=1)

    def test_filter_preserves_elapsed_time(self):
        self.assertAlmostEqual(slope([(i,90 if i==2 else i*.1) for i in (0,1,2,3,5,7,9)]),360)
        self.assertIsNone(eta_hours(2,math.nan,65))
        self.assertIsNone(eta_hours(2,-10,65))
        self.assertEqual(eta_hours(89,0,89),0)

    def test_invalid(self):
        for text in ("-1","17","nan","inf",""):
            with self.assertRaises(ValueError):
                parse(text+",0,0,25,80,5,100,300,998")

    def test_dashboard(self):
        m=Monitor(joblib.load(BUNDLE))
        self.assertIsNone(m.process(demo_line(0),0)["code"])
        for i in range(1,8):
            record=m.process(demo_line(i),i)
        self.assertIn(record["code"],range(4))
        self.assertEqual(len(record["projections"]),3)
        state={"source":"demo","current":dict(received=time.monotonic(),**record)}
        client=create_app(state).test_client()
        self.assertEqual(client.get("/").status_code,200)
        self.assertEqual(client.get("/data").json["source"],"demo")
        state["current"]["received"]-=10
        self.assertIn("error",client.get("/data").json)
        self.assertIsNone(m.process(demo_line(20),20)["code"])
