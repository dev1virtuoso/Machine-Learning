# Silicone pads — specification, stiffness, and what to buy

The two silicone pads are the **only compliant element and the only force
transducer** in the grasp cell. Each pad is bonded to the inner face of one
Galbot finger; when the gripper closes on the object the pads compress and the
camera sees the deformation. This document fixes the geometry and material so
the simulation and the real pads agree, and lists concrete Taobao-available
products.

---

## 1. Design target

| Quantity | Value | Why |
|---|---|---|
| Pad size (length × width × thickness) | 26 × 18 × 12 mm | fits the flat inner face of the Galbot finger (usable flat zone ≈ 34 × 20 mm) |
| Material | solid silicone, **Shore 00-30** (Chinese listings: “0°–10° 超软硅胶”) | low modulus is what makes the compression readable at 128×128 px |
| Young's modulus (effective) | ≈ 120 kPa | gives the target stiffness below |
| Equivalent stiffness per pad | **k = 4.7 kN/m** (≈ 4.7 N/mm) | set in `env.scene.silicone.stiffness` |
| Max useful compression | 6.5 mm (≈ 54 % strain) | force up to 45 N at 4.8 mm/pad; modelled stroke limit |
| Surface friction | high, dry, clean | silicone-on-smooth-plastic µ ≈ 0.3–1; the sim uses µ = 1.2 |
| Mounting | 3M 9448A double-sided tape, 0.15 mm | peel-and-stick, removable; optional single-sided 3M backing version |
| Quantity | 2 pads (one per finger) | symmetric measurement: F = k·(x_L + x_R) |

Why this thickness? The force-to-compression relation is

```
F = k · (x_L + x_R)          with      k = E · A / t
```

`A = 26 × 18 = 468 mm²`, `t = 12 mm`, `E = 120 kPa` ⇒ `k = 4.7 kN/m`. The
resulting compression per pad is:

| Grip force | Compression per pad | Strain |
|---|---|---|
| 4 N | 0.43 mm | 3.6 % |
| 8 N | 0.85 mm | 7.1 % |
| 16 N | 1.70 mm | 14 % |
| 31 N | 3.30 mm | 27 % |
| 45 N | 4.79 mm | 40 % |

That range is the sweet spot: at 4–45 N the pads visibly squash but never
bottom out, and the 5 mm is about 20 pixels in the 560 px camera view.

> **Do not substitute ordinary silicone sheet.** Standard “30–50°” sheet
> (Shore A 30–50, E ≈ 1–3 MPa) is 10–25× stiffer; a 12 mm pad would compress
> by < 0.4 mm at 45 N and the force would be invisible. If only Shore A 30 is
> available, reduce the pad area and thickness **and** expect a much smaller
> signal — the 0–10° / Shore 00-30 gel sheet is the right material.

---

## 2. What to buy on Taobao

Listings change, so treat the shop/listing names as search anchors: search the
keywords and pick the **0–10° / 超软** grade with **custom thickness 12 mm** and
**3M adhesive backing**. Thickness is a custom option at these shops (stock is
usually 1–10 mm), so message the seller “硅胶板 12 mm 厚，硬度 10 度以下，3M 背胶”.

| Option | Shop / listing (Taobao / 1688) | Select | Notes |
|---|---|---|---|
| **A. Recommended: solid super-soft silicone sheet** | Taobao shop **慕宜源绝缘塑胶制品**, listing “超软低硬度硅胶板 0 10 20 30 度硅胶条皮垫片耐高温减震密封圈定制” ([summary page](https://gdzrlj.com/article/22482-93-0.html)) | hardness **0 度 or 10 度**, thickness **12 mm** (custom), sheet ≥ 100 × 100 mm, **3M 背胶** | food-grade silicone, the 0–10° grades are the softest they sell; one sheet yields > 20 pads |
| **B. Alternative: soft silicone foam** | 1688 **祥晨** “硅胶发泡板 硅橡胶泡棉垫…硅胶板卷材” ([offer 593720045604](https://detail.1688.com/offer/593720045604.html)) | hardness **15–20 Shore A foam**, thickness 12 mm, 3M backing (ask), density ≈ 0.25–0.35 g/cm³ | cheaper, even softer; foam is more nonlinear and rate-dependent — re-measure `k` (below) |
| **C. Thin-sheet fallback** | Taobao “带3M背胶硅胶板自粘耐高温硅胶垫片 1/2/3/4/5 mm” listings | 5 mm × 0–10°, stack/layer to ≈ 10–12 mm, glue layers with the same 3M tape | only if 12 mm custom is unavailable; stacking adds shear hysteresis |
| **D. Avoid for this task** | Taobao “30 度超软硅胶板” from 翰翼五金旗舰店 and similar | – | Shore A 30 is too stiff for a 12 mm pad (see the warning above) |

Adhesive: the “3M 背胶” option on any of the above is usually 3M 9448A
(0.15 mm, high-temp acrylic). If buying plain sheet, add a roll of **3M 9448A
双面胶** and cut it to the pad footprint.

Silicone is also sold as “液态硅胶 0 度 / 5 度” casting rubber in small kits; if
you cast your own, aim for the same 12 mm layer and 0–10 shore gel and confirm
`k` by the procedure below.

---

## 3. Cutting, bonding, maintenance

1. Print the 26 × 18 mm template twice; cut with a fresh blade against a steel
   ruler, or have the seller die-cut. Remove dust with IPA (silicone attracts
   dust, which changes both friction and the visual cue).
2. Clean the Galbot finger's inner face (alcohol), dry. Do **not** cover the
   finger's screw heads or the rib slots; the pad sits on the flat region
   below the ribs and above the tip.
3. Apply the 3M 9448A tape to the pad, press 30 s, then press the pad onto the
   finger for 30 s. Wait 24 h before loading.
4. Replace when torn, when it has taken a permanent set (> 20 % residual
   compression after unloading), or when the surface glazes.

---

## 4. Measuring k on the real cell (do this once)

The simulation uses `k = 4.7 kN/m`; the sheet you receive will differ (batch,
hardness tolerance, shape factor from the bonded base). Calibrate:

1. Clamp the gripper with the pads mounted and **no object**. Command the
   Gripper to a series of jaw gaps `g` (SDK `set_gripper_command(width_m=...)`,
   Galbot G1 range 0–0.12 m) and read the pad compression `x = (g − g_contact)`.
   The contact gap is where force first appears; if you do not have a force
   readout, use a **digital push-pull force gauge** (0–100 N) between the pads.
2. Fit `F = k (x_L + x_R)` (slope gives k, per pad `k_pad = k/2`), replace
   `env.scene.silicone.stiffness` with the result and re-collect the dataset.
3. Check the stroke: with k = 4.7 kN/m the 45 N setpoint needs 4.8 mm per pad
   (40 % strain). If your pads give a much larger/smaller k, change the pad
   **thickness** (k ∝ 1/t) rather than the setpoints.

For foam (option B) the loading and unloading curves differ — fit at the
slow closing speed used by the demo and keep the same pads for calibration and
evaluation.

---

## 5. Where these numbers live

| Constant | Location |
|---|---|
| thickness / width / length | `env.scene.silicone.{thickness,width,length}` |
| stiffness / damping / stroke | `env.scene.silicone.{stiffness,damping,stroke}` |
| surface friction | `env.scene.silicone.friction` (not in YAML; override in config) |
| material note (Shore / E) | `env.scene.silicone.{shore,youngs_kpa}` — carried into every dataset manifest and checkpoint |
