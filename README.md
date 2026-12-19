# S.A.F.E. · Smart Alert for Flood Emergencies

**A tabletop research project by Priyanti Ghosh, Siliguri, West Bengal.**
Motivated by the Teesta and Rangit basins. The ₹9,000 build (including the Raspberry Pi 4) connects seven sensor devices to an Arduino Uno, a local dashboard, LEDs, a buzzer and a model gate.

[Research abstract](abstract.pdf) · [Full research paper (18 pages)](paper.pdf) · [Holdout metrics](results/results.json) · [Barrage table checks](results/rating_table_checks.csv) · [Test predictions](results/test_predictions.csv)

This is a laboratory demonstration, not a warning service. No measured lead time, calibrated reservoir control or field accuracy is claimed.

<p align="center">
  <img src="docs/images/safe-prototype.webp" width="53%" alt="Full S.A.F.E. tabletop tank showing the model gate, channel and front-mounted electronics">
  <img src="docs/images/safe-assembly.webp" width="43.5%" alt="Priyanti connecting the sensor wiring on the front of the tank">
</p>

*The complete tabletop model and a closer look at the wiring during assembly.*

## Start locally

Use Python 3.12 in a new virtual environment. Run from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
python -m unittest discover -s tests
python app.py
```

Open http://127.0.0.1:5000/ on the same machine. The default input is a labelled, smooth simulated level with illustrative sensor values. No serial port opens. The page polls /data once per second and hides stale readings. Training fits preprocessing on training rows only and writes build/pipeline.joblib. Use only a locally trained pipeline. The unused model.joblib is available in the history at 3909df6.

<!-- Dashboard photo from the tabletop run goes here. -->

## Paper and repository versions

Section 4.5 describes the original 100-tree classifier. Appendix C compares the 200-tree models used in the reanalysis. The original forecast script used up to ten readings, an earlier dashboard used five, and the current dashboard uses up to 30 seconds of timestamped readings.

Table 2 (p. 7) gives proposed release targets, not measured gate flows. Section 5.2 summarises the bench results; Appendix B (p. 15) lists the May readings and explains the two alerts in run C. Figure 4 compares the original simulated curves. Appendix E separately tests two policies on 80 synthetic events with matched inflows and starting storage, using archived forecasts rather than dashboard output.

AI tools assisted with debugging, simulation, data analysis and editing.

## What the data support

The study uses the unchanged [fixed CSV](dataset.csv) from commit 3909df6. SHA-256: `7c2255ffe01a8b90cefdc3840d9ae87ec766cbdf4a71b38484914532ea72a8cd`. The 6,000 synthetic records contain 3,302 Normal, 1,499 Watch, 767 Warning and 432 Flood labels. The timestamps do not establish a river time series. The model uses the supplied increments, not differences between shuffled rows.

| Method | Correct / 1,200 test rows |
|---|---:|
| Majority | 661 |
| Illustrative stage rule | 721 |
| Water level only, forest | 1,053 |
| Water level only, logistic regression | 1,094 |
| Eight features, forest | 1,192 |
| Ten features, forest or logistic regression | 1,200 |

The fixed comparison uses seed 42, a stratified 4,800/1,200 row split and 200 trees per forest. Two different models recover all ten-feature test labels. This measures synthetic separability. The photographed Gajoldoba rating tables provide a separate hydraulic calculation, not observed flood outcomes. In three May bench runs, 35 of 69 displayed rise rates (50.7%) reached the ±600 cm/h limit. The logs do not identify the software version or preserve every classifier input. The December setup uses a 16 cm sensor reference; earlier larger readings cannot be interpreted as depths in this rig.

<details>
<summary>View an earlier bench test log</summary>

![An earlier bench test with water levels from 4.5 to 6.5 cm and Low and Moderate risk labels](docs/images/bench-readings.jpg)

The earlier display recorded a water level of 5.5 cm at 20:17:12. Its risk labels differ from the current dashboard. This is a tabletop test.

</details>

## Repeat the checks

```sh
python -I reanalyse.py --data dataset.csv --out build/reanalysis
python experiments/stage_sensitivity.py
python experiments/routing.py
python simulator.py
```

- Reanalysis exports the main holdout comparison, predictions, split indices, permutation analysis, five rating checks and selected figures. It does not reconstruct historical observations or all earlier paper figures.
- Stage sensitivity solves a cubic against an assumed 89 cm target. At k = 0.8 the linear estimate is 11.8 h versus 3.6994 h on the curve. This is forecast error, not advance warning.
- The standalone routing example (separate from the paper’s 80-event comparison) uses an assumed triangular inflow and Muskingum K = 3.5 h, X = 0.2. The 2 h step gives a peak of 390.7 m³/s at hour 8; the deliberately invalid 0.5 h step illustrates undershoot. No reservoir or observed reach is fitted.
- The alternative simulator writes illustrative.csv only if absent. Its class-conditioned distributions do not recreate the fixed CSV.

## Optional tabletop input

Use `python app.py --serial /dev/ttyACM0` for read-only operation at 9600 baud. Supply one comma-separated line per sample:

```text
level_cm,rain_flag,unused_intensity,temp_C,humidity_pct,flow_L_min,turbidity_input,soil_ADC,pressure_hPa
```

The parser checks nine finite fields and rejects invalid depths. A rain switch cannot measure intensity. The app cannot detect plausible firmware placeholders. After the first reading it computes two consecutive differences. No arbitrary ×3 conversion is used. The timestamped slope uses up to 30 s of history and needs six retained samples over at least four seconds. Linear extrapolations can exceed the rig and do not control the gate.

Only an explicit --send-bench-code with --serial enables feedback to a compatible **tabletop** controller. The returned code is the larger of the classifier output and the stage-rule class. Illustrative stages of 65/89/120 cm exceed the rig and are not official gauge levels. Codes therefore depend on the model for valid bench depths. Input distributions and sampling intervals differ from training; predictions are illustrative. The December firmware is not bundled or verified. Do not use with real infrastructure.

Hardware notes: ultrasonic D9/D10, rain D7, DHT11 D2, flow D3, soil A0, turbidity A1, BMP280 I²C; indicator LEDs D4–6, buzzer D8, model servo D11, pump driver D12. The physical gate does not reproduce the discharge table or the numerical routing experiment.

![Powered prototype showing the miniature gate, rain plate, tubing and lit LEDs](docs/images/safe-gate.webp)

*The powered rig. The rain plate sits to the left of the model gate, with indicator LEDs and wiring along the front.*

## License

MIT, as stated in the original repository.
