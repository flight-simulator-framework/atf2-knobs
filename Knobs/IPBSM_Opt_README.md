# IPBSM_Opt

## Files
- `IPBSM_Opt.py`  
  Optimizer core (Gaussian fit + bootstrap, BO/LBO using a simple GP, logging, plotting helper)

- `GUIs/IPBSM_Opt_GUI.py`
  PyQt6 GUI. Saves plots, measurements and settings in the configured output directory.

- `IPBSM_Opt_Synthetic_Controller.py`  
  Test mode controller that generates a synthetic single-peak Gaussian modulation with noise.

- `IPBSM_Opt_run_synthetic_demo.py`  
  Headless smoke test (no GUI).

## Z mirror coordinates

For BO and Sequential runs, `Z scan knob` is the absolute mirror **setpoint in mm**
(M8LY, M30LY or M174LY for the selected mode). The plots, measurement CSV,
fit centers, results and sequential DAT exports use this coordinate. It is a
commanded position, not an independent readback or a beam displacement.
Ay, Ey and Coup2 keep their original relative coordinates.

A fresh scan uses the captured mirror position as its center and step-grid
origin. The BO half-width, GF sigma and step are distances in mm. For example,
a 9.033722 mm center and 0.020 mm half-width give 9.013722–9.053722 mm.
The shared instrument interface still takes a displacement from the captured
position. Only the controller converts the absolute target to this displacement.

Keep the measurements CSV, `config.json` and `machine_origin.json` together.
New machine runs store `"zscan_coordinate": "absolute_mm"` in the configuration
and result. Resume uses the saved origin. For legacy configurations without
that field, it adds the saved Z origin once to the relative bounds and rows
in memory and writes the resumed run to a new folder. The original files
remain unchanged. A missing or nonfinite Z origin stops startup.

## Run

From the installed `atf2-knobs` environment:

```bash
python -m Knobs.GUIs.IPBSM_Opt_GUI
```

The GUI constructs the ATF2 Ext machine interface. For offline work use the
synthetic controller/demo or the tests; there is no test-controller selector
in this GUI.

START does not open a routine confirmation. If a measurement trigger
(`IPBSM:FringeScan:RemoteScanStart`) has not returned to 0 within 5 seconds,
the interface resets the start/finish PVs and raises a timeout asking the
operator to check the Fringe Scan GUI's **Remote** checkbox. The optimization
pauses with **Resume / Save and End**. This is an error message inferred from
the trigger handshake, not a direct read of the checkbox.
The dialog shows **Please check that the 'Remote' checkbox on the Fringe Scan GUI is ON.**
in large bold text, with **Timeout error** below it and the action buttons at
the bottom. The original error, PV cleanup details, step and knob values are
available under **Show Details**.

## Output

Default directory:
`/atf/data/flight-simulator/IPBSMOpt/YYYY/YYYYmmdd-HHMMSS-ipbsm-bo/`
(Sequential uses the `ipbsm-seq` suffix.) Config → Save directory changes the base path.
Sequential scans also write per-axis DAT files to `/atf/data/ipbsm/plot/YYYY/`.
The headless demo keeps its DAT files with its other results under
`/atf/data/flight-simulator/IPBSMDemo/YYYY/<run>/`. Pass `--output <directory>`
to the demo to use a local base directory.

Inside:

- `measurements-<timestamp>.csv`
- `config.json`
- `fit_summary.json`
- `result.json`
- Individual history / 1D / 2D plots and fit parameters.

After normal completion or Save and End, the GUI first saves its usual plots,
then automatically writes a single PNG to
`/atf/data/tempfiles`. All final PNG plots are tiled in two columns,
preserving their aspect ratios. The file name contains the run directory name
and a unique suffix. No CSV, JSON or separate panels are copied there.
There is no confirmation dialog. A missing/unwritable NAS directory reports an
error without removing the normal outputs. If there are no valid measurements,
the run records are saved but no plots or export prompt are produced.

## GP hyperparameter modes

New GUI runs and new `OptimizerConfig` instances default to `learned_fixed`.
Loading a GUI config respects its saved mode; older files without the field
retain `legacy_fixed` for reproducibility.

- `legacy_fixed`: use explicit `gp_ard_length_scales` if present; otherwise
  use the configured per-knob `init_sigma` (falling back to `gp_length_scale`).
- `learned_fixed` uses **0.04 for Ay in 174° mode**, with or without Z.
  In 30° and 2–8° modes, Ay uses 0.08 when paired with Z and the configured
  sigma otherwise. Z uses 0.0025 with Ay and 0.002 without Ay.
  Other axes retain `init_sigma` / `gp_length_scale`. All axes
  receive a minimum length scale of two configured knob steps. Explicit
  `gp_ard_length_scales` overrides belong to legacy mode.

Values are in the respective knob's units. In 174° mode the default Ay
scan sigma remains 0.08, giving bounds of ±0.16. Switching between
hyperparameter presets does not change the
kernel, signal variance (default 0.15), noise variance (default 0.0001),
initial-point count or search bounds. Both modes update the GP predictions
as measurements arrive, but neither re-fits hyperparameters during the run.

## BO measurement position

During BO acquisition, each 1D plot shows the current quantized knob setting as
an orange dotted vertical line, blinking every 450 ms, with a numeric
`Measuring` label. The axes cover the full configured search range, including
before the first measurement. Lines track window resizing and clear after the
measurement, reuse, stop or failure. Pausing suspends blinking; resuming restores
it at the same position. These cursors are GUI overlays and are not included in
saved plots or the tempfiles montage.

## Update sigma from a GF run

In **Config → Representative Sigma Per Axis**, select the source mode and
click **Update σ from GF…**. The preview uses the most recent timestamped
Sequential/GF run with usable axis fits for that mode in the configured data
directory and its year folders. **Choose another run…** opens a folder picker.
If no matching run exists, the picker opens directly. Check the folder name
and source mode before applying.

For each checked axis, the target sigma equals the fitted sigma times the
target mode's original preset divided by the source mode's original preset.
The calculation always uses the built-in ratios, even after repeated updates.

| Axis | From 30° to 2–8° | From 30° to 174° |
| --- | ---: | ---: |
| Ay | ×2.8 | ×0.32 |
| Ey | ×3 | ×0.3 |
| Coup2 | ×(1/0.7) | ×(0.2/0.7) |
| Nonlinear knobs and GF Z | ×1 | ×1 |

Only positive, finite estimates from `fit_summary.json` → `axis_fits` are
eligible. Failed fits and BO Z scans are excluded. An axis is disabled if
any proposed value falls outside the input limits. **Apply** saves the checked
axes across all three modes. Unchecked axes and the BO Z range stay unchanged.
**Cancel** discards the preview. These controls do not start a measurement.

Manual sigma edits affect only the current mode. The GUI restores the last
operator-selected mode and saved sigma values on startup. Settings are stored
per user in `$XDG_CONFIG_HOME/atf2-knobs/ipbsm-sigma.json`, with
`~/.config` as the default config directory. Loading a saved run for Resume
or Extend does not overwrite these presets. **Reset σ…** restores the
built-in values for all modes after confirmation.

## BO step counts

Select the knobs in Main, then use **Config → BO steps** to edit **Initial points**
and **Max total steps**. The total includes initialization. The hint shows how
many additional BO steps are available. Raising the initial count above the
total also raises the total. **Use defaults** resets the current selection.

For D selected knobs, the GUI defaults to 2D + 1 initial points and 4D + 4
total steps. For example, Linear Knobs uses 7 of 16 steps for initialization
and Nonlinear Knobs uses 13 of 28. Selecting exactly Z and Ay uses a separate
9-point initial design and 20 total steps, including when selected manually.

The GUI remembers edits by dimension for the current session. The Z and Ay
settings are independent of other two-dimensional scans. Each BO run saves
its active counts in `config.json` as `n_init_random` and `bo_max_steps`.
Loading a saved BO run restores these counts. Sequential axis limits are
independent of these settings.

## Extend a saved BO run

Click **Extend BO…** and select a run folder under the configured data
directory. The folder must contain a single measurements CSV, `config.json`
and the saved machine origin. Check the run name, scan mode and knobs in
the dialog. **Additional points** defaults to 10, limited by the remaining
grid positions and the 999-step total limit. The total updates as you type.
With 20 saved points, entering 30 sets a maximum of 50 steps.

**Cancel** leaves the current selection and files unchanged. **Start extension**
uses the saved origin and all existing observations, including the last one.
BO starts directly with an unmeasured setting. EI early stopping remains
enabled for EI runs, so fewer points may be measured. The new run folder
contains the combined history and records the source and requested extension
in `config.json` and `result.json`. The source folder stays unchanged.

Use **Resume From Interrupted Run** when the last BO measurement needs
to be repeated after an interruption.

## BO progress and EI stopping

The status shows, for example, `step=8/20`. The denominator is the running
configuration's **BO max steps**, including initial points and resumed data.
During `measuring`, the numerator is the evaluation being attempted; after a
measurement it is the recorded evaluation count. Reused points also consume
this existing optimizer budget, while retries do not add an accepted point.
This is an upper limit: EI, operator stop or other enabled conditions can
end a run earlier. Editing Config during a run does not change that run's limit.

A **Total progress** bar below the enlarged status shows the full run budget.
For Sequential, it sums the selected axes' search budgets and credits an axis
fully when its stopping condition is met. For BO, it uses BO max steps and
reaches 100% on EI or other automatic completion. Manual stop preserves partial
progress. Final verification measurements are excluded from the search budget.

Live/result images automatically fit into a grid within the plot area, including
all generated 1D and 2D plots. The layout adapts to plot count and window size
without scrolling. Machine setpoint details remain available in the left panel.

The operator Config shows **Average pause ratio**, **BO steps** in BO mode,
and **Representative Sigma Per Axis**, including Z-scan Sigma. Corrector knobs are hidden in Main and Config.
Other fields, including EI thresholds and configuration file buttons, are hidden;
their underlying values and configuration-loading code are retained. Hidden
corrector axes are excluded from new GUI runs, including legacy config loads.

The underlying **EI stop rule / EI stop settings** support Threshold and
Consecutive checks; configured custom values are retained.
The condition checks the largest EI in the candidate pool after initialization,
before the next measurement. It stops when `max EI <= threshold` for the chosen
number of consecutive checks. A higher EI resets the counter. This condition
applies to EI acquisition, not UCB or the inner scans of Sequential mode.

| Preset | Threshold | Consecutive checks |
| --- | ---: | ---: |
| Aggressive | 0.003 | 2 |
| Standard (GUI default) | 0.001 | 2 |
| Careful | 0.0003 | 3 |

EI uses absolute modulation units, not relative percent: 0.001 corresponds to
0.1 percentage point of modulation. A low EI is a model prediction, not proof
that the true optimum has been reached. The core API's existing default remains
0.0001; GUI settings explicitly override it.

### Historical reference for the provisional threshold (2026-10-22)

Source: `BayesianOptimization_learned_hyperparameters_20260820.xlsx`, sheets
「比較サマリー」「run別推定」, in the local `analysis/BO2026` archive.
These contain 13 Ay+Z runs and 5 Z-only runs from April–June 2026.
For Ay+Z, the median fitted GP noise SD is 0.011289 and the median learned
leave-one-out RMSE is about 0.0267. They are fitted model diagnostics, not
direct instrument resolution or measured gains after stopping.

Start with **0.001 / 2 consecutive checks**: this is about one tenth of the
Ay+Z noise SD and is already the GUI's Standard preset. Use 0.0003 / 3 when
small improvements matter more than measurement time, or consider 0.003 / 2
for earlier termination. These are provisional choices, not a threshold
optimization demonstrated by the archive. Z-only noise estimates vary widely
and some approach the fitting lower bound, so they do not support a universal
noise-derived threshold. The raw candidate-EI histories for these 18 runs were
not available in that archive; missed improvement and time savings at each
threshold have not been established. Confirm with continued measurements
after a proposed stop, under the same GP configuration, before treating a
threshold as validated for operation or for other knob combinations.

## Offline regression checks

```bash
QT_QPA_PLATFORM=offscreen python -m unittest \
  Knobs.tests.test_ipbsm_completion \
  Knobs.tests.test_ipbsm_extend \
  Knobs.tests.test_ipbsm_sigma \
  Knobs.tests.test_ipbsm_gui_startup \
  Knobs.tests.test_bo2026_hyperparameters -v
```

These tests replace the machine controller and write exports to temporary
directories. They do not test actual NAS permissions or real-machine operation.
