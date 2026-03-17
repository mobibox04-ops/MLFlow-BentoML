# GSY8B Solar Generation Forecasting Dataset - Column Definitions

## Dataset Columns and Units

### Target Variable
| Column | Unit | Description |
|--------|------|-------------|
| `e_kwh_5m` | kWh | Energy generated in 5-minute interval (derived target for forecasting) |

### Power Generation
| Column | Unit | Description |
|--------|------|-------------|
| `p_ac_system_w` | W | Total AC power output (sum of 3 inverters) |
| `p_ac_inv1_w` | W | AC power from inverter Id161953.1 (112.5 kWp, ABB PVS-100-TL) |
| `p_ac_inv2_w` | W | AC power from inverter Id161953.2 (105.0 kWp, ABB PVS-100-TL) |
| `p_ac_inv3_w` | W | AC power from inverter Id161953.3 (52.5 kWp, ABB PVS-50-TL) |

### Environmental Conditions  
| Column | Unit | Description |
|--------|------|-------------|
| `srad_w_m2` | W/m² | Plane-of-Array solar irradiance (Si-I-420-T sensor) |
| `t_celsius` | °C | Ambient temperature (PT100 compact BM sensor) |

### Grid Quality
| Column | Unit | Description |
|--------|------|-------------|
| `m_ac_pf_cosphi` | - | Power factor (cosine phi) |
| `m_ac_q_var` | var | Reactive power |
| `m_ac_s_va` | VA | Apparent power |
| `m_ac_u_v` | V | Grid voltage |
| `m_ac_f_hz` | Hz | Grid frequency |

### Metadata
| Column | Type | Description |
|--------|------|-------------|
| `system_key` | string | Solar park identifier (GSY8B) |
| `timestamp` | datetime | Measurement timestamp (Europe/Bucharest timezone) |

## Target Calculation
```
E_kWh_5m = max(P_AC_System_W, 0) / 1000 * (5/60)
```

## System Configuration
- **Location**: 44.430876°N, 26.004572°E, 91m elevation
- **Capacity**: 270 kWp DC total (112.5 + 105.0 + 52.5 kWp)
- **Orientation**: 10° tilt, 210° azimuth
- **Installation**: Roof-mounted without tracking
- **Modules**: LONGI Solar LR4-60HPH-375M (720 total)

