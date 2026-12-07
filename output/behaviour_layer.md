# Steps 7-10: Behaviour layer

- 12 features, 3 seeds (mean ± std). Thresholds: autoencoder = 95th percentile of normal val error; classifier = probability 0.5.
- Device types are guessed from names (TYPE_RULES in the script).
- Attack windows exist for one device only; attack labels are 0/1 inferred from file names (no attack type).

## Step 7: autoencoder per device type

'False alarm' = normal test windows flagged. 'Impersonation' = normal test windows of OTHER device types fed to this type's autoencoder (should be flagged).

| device type | train windows | false alarm | impersonation AUROC | impersonation detected |
|---|---|---|---|---|
| camera | 521 | 0.180 ± 0.008 | 0.829 ± 0.034 | 0.541 ± 0.070 |
| coffee_maker | 335 | 0.048 ± 0.011 | 0.998 ± 0.000 | 1.000 ± 0.000 |
| sentry | 557 | 0.037 ± 0.007 | 0.984 ± 0.001 | 0.969 ± 0.001 |
| smart_bulb | 335 | 0.061 ± 0.034 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| smart_plug | 181 | 0.018 ± 0.000 | 0.977 ± 0.006 | 0.659 ± 0.036 |
| smart_tv | 1566 | 0.078 ± 0.009 | 0.954 ± 0.006 | 0.841 ± 0.054 |
| uprint | 867 | 0.153 ± 0.003 | 0.945 ± 0.003 | 0.899 ± 0.003 |
| voice_assistant | 1019 | 0.000 ± 0.000 | 0.996 ± 0.000 | 0.226 ± 0.008 |
| weather_station | 383 | 0.013 ± 0.004 | 0.974 ± 0.003 | 0.904 ± 0.019 |

Attack windows on type **uprint** (509 windows, 101 in test; the autoencoder never saw attacks):

- AUROC (normal test vs attack): 0.814 ± 0.021
- Attack windows detected, all: 0.516 ± 0.009, test only: 0.505 ± 0.014

## Step 8: LightGBM attack vs normal

| training normal data | attack detected | false alarm (same type) | false alarm (other types) | AUROC (same type) | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| all_normal | 0.970 ± 0.000 | 0.087 ± 0.000 | 0.000 ± 0.000 | 0.987 ± 0.000 | 0.803 ± 0.000 | 0.970 ± 0.000 | 0.879 ± 0.000 |
| attack_type_normal_only | 0.960 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | 0.985 ± 0.000 | 0.890 ± 0.000 | 0.960 ± 0.000 | 0.924 ± 0.000 |

('same type' = windows from device types that have attack data, i.e. uprint.)

## Step 9: fusion (alert = autoencoder OR classifier), test windows

| set | autoencoder | classifier | OR fusion |
|---|---|---|---|
| attack windows: detected | 0.505 ± 0.014 | 0.970 ± 0.000 | 0.970 ± 0.000 |
| normal, same type: false alarm | 0.153 ± 0.003 | 0.087 ± 0.000 | 0.212 ± 0.005 |
| normal, all types: false alarm | 0.072 ± 0.002 | 0.013 ± 0.000 | 0.080 ± 0.002 |

False alarm by device type (OR fusion):

- camera: 0.180 ± 0.008
- coffee_maker: 0.048 ± 0.011
- sentry: 0.037 ± 0.007
- smart_bulb: 0.061 ± 0.034
- smart_plug: 0.018 ± 0.000
- smart_tv: 0.078 ± 0.009
- uprint: 0.212 ± 0.005
- voice_assistant: 0.000 ± 0.000
- weather_station: 0.013 ± 0.004

## Step 10: why was it flagged?

Global SHAP importance of the attack classifier (mean |SHAP|, seed 0):

- win_std: 1.423
- iat_min: 1.186
- bytes_sum: 0.628
- frac_port_mqtt: 0.550
- bytes_max: 0.531
- frac_tcp: 0.404
- frac_small_pkt: 0.337
- bytes_mean: 0.293

Example alerts are in `alert_explanations.csv` (SHAP for classifier alerts, reconstruction error for autoencoder-only alerts).