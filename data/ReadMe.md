# Data

The data is taken from [simglucose](https://github.com/jxx123/simglucose). The data describes the 30 virtual Type 1 diabetes patients of the UVA/Padova simulator - 10 adolescents, 10 adults, 10 children.

| File | simglucose file | Content |
|---|---|---|
| `therapy.csv` | `Quest.csv` (renamed) | Clinical therapy settings for each patient |
| `vpatient_params.csv` | `vpatient_params.csv` | Physiological parameters and initial states for each patient |

Both files use the same patient names (`adolescent#001` … `child#010`). The data and descriptions are taken from simglucose (TODO: Add citation of paper).

## `therapy.csv`

These are the settings a clinician would write down for each patient. The bolus calculator and the basal-bolus baseline controller will use these.

| Name | What it is | Unit |
|---|---|---|
| `Name` | Patient ID | – |
| `CR` | Carbohydrate ratio: grams of carbs covered by 1 U of insulin | g/U |
| `CF` | Correction factor (insulin sensitivity factor): how far 1 U of insulin lowers blood glucose | mg/dL per U |
| `Age` | Patient age | years |
| `TDI` | Total daily insulin | U/day |

Standard meal bolus: `bolus = carbs / CR + (G - G_target) / CF` when `G > G_target`.

## `vpatient_params.csv`

These are the parameters of the UVA/Padova 2008 model. All masses and volumes are per kg of body weight (unless mentioned otherwise).

### Identification

| Column | Meaning |
|---|---|
| `Name` | Patient ID |
| `i` | Index of the patient in the original UVA/Padova cohort |
| `patient_history` | Unused |

### Initial state (`x0_ 1` … `x0_13`)

The 13 ODE states at t = 0, at basal steady state.

| Column | State | Unit | Basal value |
|---|---|---|---|
| `x0_1` | `Qsto1`: solid glucose in the stomach | mg | 0 |
| `x0_2` | `Qsto2`: liquid (ground) glucose in the stomach | mg | 0 |
| `x0_3` | `Qgut`: glucose in the intestine | mg | 0 |
| `x0_4` | `Gp`: glucose mass in plasma and fast-equilibrating tissues | mg/kg | = `Gpb` |
| `x0_5` | `Gt`: glucose mass in slow-equilibrating tissues | mg/kg | = `Gtb` |
| `x0_6` | `Ip`: insulin mass in plasma | pmol/kg | = `Ipb` |
| `x0_7` | `X`: insulin action on glucose utilization | pmol/L | 0 |
| `x0_8` | `I1`: delayed insulin signal, first compartment | pmol/L | = `Ib` |
| `x0_9` | `Id`: delayed insulin signal, second compartment (acts on liver glucose production) | pmol/L | = `Ib` |
| `x0_10` | `Il`: insulin mass in the liver | pmol/kg | = `Ilb` |
| `x0_11` | `Isc1`: subcutaneous insulin, non-monomeric | pmol/kg | = `isc1ss` |
| `x0_12` | `Isc2`: subcutaneous insulin, monomeric | pmol/kg | = `isc2ss` |
| `x0_13` | `Gs`: subcutaneous (interstitial) glucose that the CGM reads | mg/kg | = `Gpb` |

Blood glucose in mg/dL is `Gp / Vg`. CGM glucose is `Gs / Vg`.

### Body and basal steady state

| Column | Meaning | Unit |
|---|---|---|
| `BW` | Body weight | kg |
| `Gb` | Basal plasma glucose concentration | mg/dL |
| `Gpb` | Basal glucose mass in plasma (`Gb · Vg`) | mg/kg |
| `Gtb` | Basal glucose mass in tissue | mg/kg |
| `Ib` | Basal plasma insulin concentration (`Ipb / Vi`) | pmol/L |
| `Ipb` | Basal insulin mass in plasma | pmol/kg |
| `Ilb` | Basal insulin mass in the liver | pmol/kg |
| `EGPb` | Basal endogenous (liver) glucose production | mg/kg/min |
| `Rdb` | Basal glucose disappearance rate (equals `EGPb` at steady state) | mg/kg/min |
| `PCRb` | Basal plasma clearance rate (`Rdb / Gb`) | dL/kg/min |
| `HEb` | Basal hepatic insulin extraction (fraction) | – |
| `u2ss` | Steady-state basal insulin infusion | pmol/kg/min |
| `isc1ss`, `isc2ss` | Steady-state subcutaneous insulin in compartments 1 and 2 | pmol/kg |

Basal pump rate in U/h: `u2ss · BW / 6000 · 60` (1 U = 6000 pmol).

### Meal absorption (gastrointestinal)

| Column | Meaning | Unit |
|---|---|---|
| `kmax` | Maximum gastric emptying rate | 1/min |
| `kmin` | Minimum gastric emptying rate | 1/min |
| `kabs` | Rate of glucose absorption from the gut into plasma | 1/min |
| `b` | Fraction of the meal at which gastric emptying has slowed to halfway between `kmax` and `kmin` | – |
| `d` | Fraction of the meal at which gastric emptying has recovered to halfway between `kmin` and `kmax` | – |
| `f` | Fraction of intestinal glucose that reaches plasma | – |
| `dosekempt` | Reference meal dose in the gastric emptying function | mg |

### Glucose kinetics and utilization

| Column | Meaning | Unit |
|---|---|---|
| `Vg` | Glucose distribution volume | dL/kg |
| `k1` | Rate from plasma to tissue glucose | 1/min |
| `k2` | Rate from tissue to plasma glucose | 1/min |
| `Fsnc` | Insulin-independent glucose use (brain, red blood cells) | mg/kg/min |
| `Vm0` | Basal (insulin-independent part of) maximum tissue glucose use | mg/kg/min |
| `Vmx` | How much insulin increases maximum tissue glucose use (insulin sensitivity of muscle/fat) | mg/kg/min per pmol/L |
| `Km0` | Michaelis–Menten constant for tissue glucose use | mg/kg |
| `p2u` | Rate of insulin action on peripheral glucose use | 1/min |

### Liver glucose production

`EGP = kp1 - kp2 · Gp - kp3 · Id`, cut off at 0.

| Column | Meaning | Unit |
|---|---|---|
| `kp1` | EGP extrapolated to zero glucose and zero insulin | mg/kg/min |
| `kp2` | Liver glucose effectiveness | 1/min |
| `kp3` | Strength of insulin's suppression of liver glucose production | mg/kg/min per pmol/L |
| `ki` | Rate of the delayed insulin signal (`I1`, `Id`) | 1/min |

### Kidney excretion

| Column | Meaning | Unit |
|---|---|---|
| `ke1` | Glomerular filtration rate | 1/min |
| `ke2` | Renal threshold | mg/kg |

### Insulin kinetics

| Column | Meaning | Unit |
|---|---|---|
| `Vi` | Insulin distribution volume | L/kg |
| `m1` | Rate from liver to plasma insulin | 1/min |
| `m2` | Rate from plasma to liver insulin | 1/min |
| `m4` | Rate of peripheral insulin clearance | 1/min |
| `m30` | Basal rate of hepatic insulin clearance (`HEb · m1 / (1 - HEb)`) | 1/min |
| `m5` | Sensitivity of hepatic extraction to insulin secretion | min·kg/pmol |
| `CL` | Insulin clearance | L/min |

### Subcutaneous insulin delivery

| Column | Meaning | Unit |
|---|---|---|
| `kd` | Rate from non-monomeric (`Isc1`) to monomeric (`Isc2`) insulin | 1/min |
| `ka1` | Absorption rate of non-monomeric insulin into plasma | 1/min |
| `ka2` | Absorption rate of monomeric insulin into plasma | 1/min |

### CGM sensor

| Column | Meaning | Unit |
|---|---|---|
| `ksc` | Rate at which subcutaneous glucose (`Gs`) follows plasma glucose | 1/min |

## References

TODO: add reference to simglucose and citation for papers.
