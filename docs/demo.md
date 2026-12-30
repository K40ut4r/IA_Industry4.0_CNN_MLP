# Demo guide: two industrial scenarios in 10 minutes

This guide plays two cases with opposite answers, through the dashboard:

1. **A new tool on a known machine.** The model can be trusted, and the interval triggers inspection before the tool is worn out.
2. **A machine the model has never seen.** The platform says so at once, calibrates from inspections, and stays conservative.

Every number below comes from replays with the default configuration (`abs` intervals, nominal 90%, margin 0 µm, `cv_tools` familiarity threshold). Replays are deterministic, so you will see the same values.

**Before you start:** the stack is running (`docker compose up -d`, see [deployment.md](deployment.md)) and the dashboard is open at http://127.0.0.1:8501. The orange banner at the top of every page is permanent: this is a replay of recorded data, not a live machine.

## Scenario 1: LOTO-T8, a new tool on a known machine

The model was trained on 8 tools, including T7 and T9 from the same machine (M3). Tool T8 was never seen.

1. **Start the replay.** In the sidebar, choose **Scenario → LOTO-T8**. On **Operations Overview**, click **Start**, then **Next layer**:
   - *Machine familiarity* becomes **familiar**: the controller signals look like a training machine;
   - *Calibration (E8)* shows **not required**.
2. **Watch the decisions.** Click **Next layer** a few more times. Each completed layer gets an estimate, an interval, and the recommendation **Continue monitoring**, with the reason `BELOW_THRESHOLD`.
3. **See the inspection trigger.** Keep going to layer 8. The recommendation turns to **Inspect now** (`UPPER_BOUND_AT_THRESHOLD`): the estimate is 66 µm, but the upper bound is 102 µm ≥ 100 µm. The request appears in the **Inspection queue**.
4. **Check it against the labels.** Open **Predictive Intelligence**, choose tool 8, and switch on **Show reference labels**. The dataset's reference wear crosses 100 µm only at layer 13, and the point estimate alone would have waited until layer 15. The interval gave about 5 layers of warning, where the estimate alone would have been 2 layers late. This is E10's finding at the scale of one tool.

## Scenario 2: LOMO-M3, a machine the model has never seen

The model was trained only on machines M1 and M2. Machine M3 and its tools T7–T9 are new.

1. **Start with a calibration tool.** Choose **Scenario → LOMO-M3**. Under **Replay configuration**, leave **Calibration tool (cut first) = 7**, then click **Start** and **Next layer**.
2. **The unfamiliar alarm.** After the first layer (29 runs), *Machine familiarity* is **unfamiliar**: all 29 runs exceed the E6 threshold.
   - The reason text reads: *Controller signals differ from every training machine (E6). This flags unfamiliar input; it is not a measured error.*
   - The recommendation is **Calibration inspection**.
   - The model is not declared wrong. The platform asks for evidence.
3. **Calibrate from inspections.** Click **Next layer** 7 more times. Each layer of tool 7 gets a calibration inspection, simulated from the dataset's interpolated labels and marked as such. After layer 7, *Calibration (E8)* shows **calibrated, 8 / 8 inspections**: a machine offset of **−44.7 µm**.
4. **Why the offset is needed.** Open **Engineering Investigation** and pick tool 7, layer 0:
   - the uncorrected estimate is about 82 µm, while the reference label is 21 µm;
   - this is the over-estimation on M3 that E1 and E7 documented.

   Then pick a late layer, for example tool 7, layer 20, once it is played:
   - the waterfall goes from the **baseline** (80.6 µm, the mean model output on training data) to the **model estimate** (146.6 µm);
   - the **decision estimate** after the offset is 101.9 µm;
   - the page says it plainly: *these values explain the model's estimate, not the physical cause of tool wear*.
5. **A conservative decision.** Return to **Operations Overview** and click **Step 100 runs** a few times:
   - **Width:** on an unseen machine the intervals use cross-machine calibration, about 89 µm wide. That is wider on purpose, because the naive calibration under-covers there.
   - **Decision:** tool 7 is flagged at layer 13 (corrected estimate 59 µm, upper bound 103 µm). Its reference wear crosses 100 µm at layer 15.
   - **Without calibration:** the upper bound was above 100 µm from the first layer, which amounts to always inspecting.
6. **The honest part.** On **Predictive Intelligence**, tool 8, with reference labels on:
   - after the offset, the estimate falls 10–35 µm below the reference from layer 1 on, though the reference stays inside the interval;
   - E8 found this too: one constant offset does not fully fix M3.
7. **Evidence, not recalibration.** In the **Inspection queue**, choose an open request, enter a measured VB and click **Record operator measurement**:
   - the platform answers *"Operator measurement recorded. This observation is stored as evidence and has not been used to recalibrate the model."*;
   - the calibration state does not change.
8. **Look at the raw data.** Open **Machine Explorer**:
   - the controller (500 Hz) and dynamometer (25 kHz) signals of any played run;
   - under **Cross-machine differences (E4)**, how M3's force level differs from M1's and M2's at the same wear.

## Monitoring the application

Open Grafana at http://127.0.0.1:3001 (no login). Add `?theme=light` to a URL for the light theme.

- **Platform overview:** API status, uptime, bundle verification (12 OK), replays resumed or rejected at startup, steps per second, unfamiliar machines, open inspection requests, request rate and p95 latency by route.
- **Replay pipeline:** progress of each scenario's latest replay, replays by status, step rate and step latency.
- **Model and decisions:**
  - inference latency by stage (run estimate, layer, interval, familiarity);
  - familiarity and E8 calibration state of the running replays;
  - open inspection requests, layers decided by action, and the reason codes behind them.

These panels show whether the platform works, not whether the model is accurate: there are no live labels. Prometheus (http://127.0.0.1:9091/alerts) holds 6 alert rules, for example `BundleVerificationFailed` and `ReplayRejectedOnStartup`. No notifications are configured (there is no Alertmanager), so a firing alert is only visible on that page.

## Reset

**Reset** on Operations Overview closes the current replay (its evidence is kept) so that the next **Start** begins at step 0. Earlier replays stay available read-only in the sidebar's **Replay** selector.

## Talking points

| Question | Where the answer is |
|---|---|
| Why not just use the model's estimate? | Scenario 1, step 4: the point estimate is late; the interval is early |
| What happens on a new machine? | Scenario 2, steps 2–5: alarm, calibration, wider intervals |
| Can I trust an explanation? | Scenario 2, step 4: it explains the model, not the physics |
| Does user input change the model? | Scenario 2, step 7: no, it is stored as evidence |
| How do you know the container computes what the research did? | **Data & Model Quality** → reproduction checks; `scripts/platform_replay_check.py` |
