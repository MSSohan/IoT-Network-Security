# Steps 4-5: Unknown-device detection and enrollment

- 12 features (selected), 3 seeds (mean ± std)

## Step 4: unknown detection, AUROC and detection at two thresholds

Unknown = all windows of the 3 holdout devices. Known = test windows of the 12 known devices.
'p95' = accept 95% of known val windows (needs no unknown data).
'LOO' = Youden threshold tuned on the OTHER holdout devices, scored on the held-out one.

| score | AUROC | p95: unknown detected | p95: known rejected | LOO: unknown detected | LOO: known rejected |
|---|---|---|---|---|---|
| mahalanobis | 0.854 ± 0.011 | 0.330 ± 0.123 | 0.058 ± 0.003 | 0.457 ± 0.076 | 0.161 ± 0.020 |
| energy_embedding | 0.833 ± 0.006 | 0.267 ± 0.098 | 0.054 ± 0.002 | 0.543 ± 0.010 | 0.164 ± 0.022 |
| lgbm_maxprob | 0.879 ± 0.000 | 0.459 ± 0.000 | 0.056 ± 0.000 | 0.602 ± 0.000 | 0.160 ± 0.000 |
| lgbm_energy | 0.878 ± 0.000 | 0.579 ± 0.000 | 0.055 ± 0.000 | 0.582 ± 0.000 | 0.160 ± 0.000 |

Per holdout device, Mahalanobis, LOO threshold (detection rate):

- 1c:fe:2b:98:16:dd (Amazon Alexa Eco Dot 1 BT): 0.405 ± 0.205
- 84:f3:eb:0d:7f:2e (att_sent_uprint_15_1): 0.016 ± 0.011
- 70:ee:50:6b:a8:1a (Netatmo Weather Station BT1): 0.950 ± 0.018

## Step 5: prototype enrollment (no retraining)

Known-device accuracy with the 12-device registry: 0.904 ± 0.005

Fingerprint = contrastive encoder embedding. 'Raw' = same procedure on the standardized
features without the encoder (diagnostic: is the encoder the bottleneck?).

| enrollment traffic | new device (fingerprint) | known (fingerprint) | new device (raw) | known (raw) |
|---|---|---|---|---|
| 0.5 min (6 windows) | 0.454 ± 0.024 | 0.807 ± 0.035 | 0.525 ± 0.000 | 0.502 ± 0.000 |
| 1.0 min (12 windows) | 0.427 ± 0.058 | 0.823 ± 0.040 | 0.462 ± 0.000 | 0.481 ± 0.000 |
| 2.0 min (24 windows) | 0.462 ± 0.039 | 0.787 ± 0.026 | 0.525 ± 0.000 | 0.426 ± 0.000 |
| 5.0 min (60 windows) | 0.508 ± 0.017 | 0.780 ± 0.028 | 0.528 ± 0.000 | 0.424 ± 0.000 |

Per new device, enrolled from 12 windows (1 min); 'confused with' is from seed 0:

- 1c:fe:2b:98:16:dd (Amazon Alexa Eco Dot 1 BT): accuracy 0.504 ± 0.067; most often confused with ac:f1:08:4e:00:82 (LG SMART TV BT) (37% of its windows)
- 84:f3:eb:0d:7f:2e (att_sent_uprint_15_1): accuracy 0.374 ± 0.066; most often confused with 50:02:91:c9:4b:b5 (dec_8_sentry) (64% of its windows)
- 70:ee:50:6b:a8:1a (Netatmo Weather Station BT1): accuracy 0.224 ± 0.110; most often confused with c4:dd:57:13:07:c6 (Gosund Bulb BT) (38% of its windows)