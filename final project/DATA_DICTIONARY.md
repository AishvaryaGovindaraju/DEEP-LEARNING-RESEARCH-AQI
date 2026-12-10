<!-- PROVENANCE: Copied from the predecessor project (DEEP LEARNING RESEARCH AQI/aqi_robust_forecasting), which curated the same 5 Delhi CPCB station CSVs now living in AQI_DL/AQI_DL/data/. Content verified applicable unchanged: station profiles, column definitions, sampling cadence, and date range all match this project's data/*.csv files. -->

# Data Dictionary and Verification Report

**Dataset Source:** Central Pollution Control Board (CPCB) continuous air quality monitoring stations in Delhi, India.  
**Curated In:** `aqi_robust_forecasting/data/`  
**License:** Open Government Data (OGD) Platform India / Public Research Archive.

---

## 1. Monitoring Station Profiles

| Station Name | Setting / Environment Type | Coordinates / Location | Notable Sensor Conditions |
| :--- | :--- | :--- | :--- |
| **Anand Vihar** | High-Traffic Transit Hub & Border Industrial | East Delhi (28.65°N, 77.31°E) | Balanced natural missingness (5.3%–9.4%) across all sensors. High peak particulate pollution. |
| **Bawana** | Heavy Industrial Area | North-West Delhi (28.79°N, 77.03°E) | Severe telemetry failure on Benzene (99.8% missing) and Toluene (68.0% missing). |
| **DTU** | Academic / Suburban Green | North Delhi (28.75°N, 77.11°E) | Severe telemetry failure on Toluene (95.4% missing); Benzene 5.5% missing. |
| **Vivek Vihar** | Dense Residential & Urban Road | East Delhi (28.67°N, 77.32°E) | Low missingness (1.0%–5.8%), relatively reliable telemetry across all 12 channels. |
| **Wazirpur** | Industrial & Dense Urban | North-West Delhi (28.69°N, 77.16°E) | Low missingness (1.5%–4.6%), steady operational records. |

---

## 2. Feature Definitions & Sensor Specifications

All sensor readings represent 8-hour block averages (time stamps at 00:00, 08:00, 16:00 IST) from January 1, 2019 to December 10, 2020 (total 2,128 steps per station).

| Column Name | Parameter Description | Measurement Unit | Typical Method | Plausible Range | Observed Range (All Stations) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **From Date** | Start timestamp of 8h window | `DD-MM-YYYY HH:MM` | ISO 8601 compatible | 2019-01-01 to 2020-12-10 | Monotonic regular step (+8 hours) |
| **PM10** | Particulate Matter $\le 10\ \mu m$ | $\mu g/m^3$ | Beta-attenuation / Optical | $0 - 1000$ | $6.88 - 1000.00$ |
| **NO** | Nitric Oxide | $\mu g/m^3$ | Chemiluminescence | $0 - 500$ | $0.27 - 490.90$ |
| **NO2** | Nitrogen Dioxide | $\mu g/m^3$ | Chemiluminescence | $0 - 400$ | $0.20 - 360.51$ |
| **WS** | Wind Speed | $m/s$ | Ultrasonic / Cup anemometer | $0 - 25$ | $0.20 - 15.00$ |
| **CO** | Carbon Monoxide | $mg/m^3$ | NDIR / Gas filter correlation | $0 - 20$ | $0.00 - 7.84$ |
| **Benzene** | Volatile Organic Hydrocarbon | $\mu g/m^3$ | Gas Chromatography / PID | $0 - 50$ | $0.00 - 40.86$ |
| **NOx** | Total Oxides of Nitrogen | $\mu g/m^3$ | Chemiluminescence | $0 - 500$ | $0.00 - 472.48$ |
| **Ozone** | Surface Ground-Level Ozone ($O_3$) | $\mu g/m^3$ | UV Photometry | $0 - 300$ | $0.10 - 186.68$ |
| **SO2** | Sulfur Dioxide | $\mu g/m^3$ | UV Fluorescence | $0 - 200$ | $0.50 - 108.51$ |
| **NH3** | Ammonia | $\mu g/m^3$ | Chemiluminescence | $0 - 400$ | $0.03 - 300.65$ |
| **Toluene** | Volatile Aromatic Hydrocarbon | $\mu g/m^3$ | Gas Chromatography / PID | $0 - 500$ | $0.00 - 450.98$ |
| **PM2.5 (Target)** | Fine Particulate Matter $\le 2.5\ \mu m$ | $\mu g/m^3$ | Beta-attenuation / Optical | $0 - 1000$ | $3.21 - 994.00$ |

---

## 3. Data Integrity & Verification Checklist

1. **Timestamp Verification**:
   - Every station has exactly 2,128 records.
   - Timestamps strictly monotonic; exactly 8.0-hour spacing between consecutive observations without missing timestamps or duplicate entries.
2. **Measurement Realism**:
   - No negative concentrations (clipped or recorded as 0.00).
   - High particulate peaks ($PM_{2.5} > 800\ \mu g/m^3$) coincide with winter inversion and crop residue burning periods (October–November 2019 and 2020), which is well-documented in atmospheric literature for the National Capital Region (NCR).
3. **Derived vs Observed Values**:
   - $PM_{2.5}$ and all gas channels are raw sensor recordings reported by CPCB stations, not mathematically estimated proxy indices.
   - The target $PM_{2.5}$ is an actual concentration measurement in $\mu g/m^3$.
4. **Information Availability at Forecast Issue Time**:
   - Features at time $t$ contain only information recorded up to and including time $t$.
   - Forecast targets are evaluated strictly for future steps $t+1, \dots, t+n_{out}$.
