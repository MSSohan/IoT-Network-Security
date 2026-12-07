# Results: steps 1-10 of the plan (all numbers are mean over 3 seeds unless noted)

Scripts: `03_feature_selection.py` (step 1), `02_train_models.py` (steps 2-3, already in the repo),
`04_open_set_enroll.py` (steps 4-5), `06_mud_verify.py` (step 6), `05_behaviour_layer.py` (steps 7-10).
Detailed tables: `feature_selection.md`, `open_set_enroll.md`, `mud_verify.md`, `behaviour_layer.md`.

## Read this first: limits of the data
- **No attack-type labels.** Attack labels are 0/1, inferred from file names. Step 8 is "attack vs normal",
  not "flood / brute force / replay / spoofing".
- **Attack windows exist for one device only** (`b8:27:eb:d7:50:f4`, 509 windows, one capture). Test = the last 20% of that capture.
- **Device types are not in the data.** `TYPE_RULES` in `05_behaviour_layer.py` guesses them from names. Please check.
- **Most devices were captured on one day**, so train/val/test is a chronological split inside one session (optimistic).
- Holdout "unknown" devices include same-model siblings of known devices (Netatmo 70:ee vs 3c:18, uprint 84:f3 vs 9c:9c).
- LightGBM runs are deterministic here, so its "± 0.000" is not real uncertainty.

## Step by step

| # | Step | Result | Honest reading |
|---|---|---|---|
| 1 | Feature selection (MI + SHAP + ablation) | 12 of 31 features kept. Test macro-F1 0.982 (12 features) vs 0.976 (all 31). | The difference is within noise, so the claim is "same accuracy with fewer features". Ablation: dropping `ip_tcp_hdr` costs -0.094 val macro-F1, `timing` -0.030, `pkt_size` -0.023, `destination` -0.015. Dropping `ports` (-0.0003), `protocol` (-0.0026) or `volume` (-0.0029) changes almost nothing, so "each group helps" is NOT supported for these three. |
| 2 | LightGBM device identification | Accuracy 0.978, macro-F1 0.975 (31 features, from `results.md`) | Already done by `02_train_models.py`. |
| 3 | Contrastive encoder | kNN accuracy 0.906 (31 features); nearest-prototype 0.911 (12 features) | Already done by `02_train_models.py`; reused in `04`. |
| 4 | Unknown-device detection | AUROC: Mahalanobis 0.853, energy 0.831, LightGBM max-prob 0.879, LightGBM energy 0.878. With a threshold tuned on the other holdout devices: 49.5% of unknown windows detected, 16.6% of known windows wrongly rejected. | Mahalanobis does **not** beat the LightGBM baseline here. Per holdout device: Netatmo 93%, Alexa 55%, uprint 84:f3 only 1% (it looks like other known uprint devices). |
| 5 | Add a device (prototype enrollment, no retraining) | New-device accuracy 43-52% for 0.5-5 minutes of enrollment traffic. Known-device accuracy falls from 0.911 to 0.81-0.85. | Weak. The same procedure on raw features gives 46-53%, so the encoder is not the only bottleneck: one mean per device is a poor model for this data. A multi-prototype or kNN registry is the obvious next thing to try. |
| 6 | MUD + signature check | Signature: genuine package accepted; file modified after signing rejected; re-signed by an attacker CA rejected. Behaviour (valid signature): the device itself accepted 90.7% (camera only 28%); other device types rejected 92.0%; **the attack capture accepted 100%**. | The signature part works. Profiles are synthetic (built from your captures). A port-level MUD profile catches "wrong device", not "right ports, abnormal behaviour" - that is what step 7-9 are for. |
| 7 | Autoencoder per device type | False alarm 0-18% per type; impersonation AUROC 0.83-1.00. On the attack capture: AUROC 0.814, 50.5% of attack windows detected at 15.3% false alarm. | Useful for "is this the right kind of device", weak for this attack. The 95th-percentile threshold is too loose for voice_assistant (impersonation detected only 23% despite AUROC 0.996). |
| 8 | LightGBM attack vs normal | Attack detected 97.0%, false alarm 8.7% on uprint normal and 0.0% on other types, F1 0.879. A different model (ExtraTrees) gives 96.0%. | Optimistic: one device, one capture, test windows come from the same capture as training. It does not show generalization to other attacks or devices. |
| 9 | Fusion (autoencoder OR classifier) | Attack detected 97.0% (same as the classifier alone). False alarm on uprint normal rises from 8.7% to 21.2%; across all types from 1.3% to 8.0%. | On this data the OR rule adds false alarms without detecting more. It may pay off once there are several attack types. |
| 10 | SHAP explanations | Top features of the attack classifier: `win_std`, `iat_min`, `bytes_sum`, `frac_port_mqtt`, `bytes_max`. | Attack windows show huge TCP window variance, zero minimum inter-arrival time and `bytes_max` = 166. Examples in `alert_explanations.csv`. |
