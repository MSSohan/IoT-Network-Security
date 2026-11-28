# Results (Mean ± Standard Deviation Across 3 Seeds)

## C01/C02 Known Device Identification (Test)
- LightGBM: Accuracy 0.978 ± 0.000, Macro-F1 0.975 ± 0.000
- RandomForest: Accuracy 0.932 ± 0.001, Macro-F1 0.950 ± 0.001
- Contrastive Encoder + kNN: Accuracy 0.906 ± 0.004, Macro-F1 0.933 ± 0.003

## C02 Unknown Device Detection (Holdout Devices)
- Mahalanobis AUROC: 0.845 ± 0.003
- LightGBM (Max-Probability) AUROC: 0.850 ± 0.000
- Known Device Acceptance Rate: 0.946 ± 0.005
- Unknown Device Detection Rate: 0.312 ± 0.043

## C03 Autoencoder (Normal vs. Attack Captures)
- b8:27:eb:d7:50:f4: AUROC 0.822 ± 0.007, Attack Detection Rate 0.640 ± 0.003, False Alarm Rate 0.199 ± 0.037