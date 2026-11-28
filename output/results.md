# ফলাফল (3টা seed-এর গড় ± বিচ্যুতি)

## C01/C02 পরিচিত ডিভাইস চেনা (test)
- LightGBM   : accuracy 0.978 ± 0.000, macro-F1 0.975 ± 0.000
- RandomForest: accuracy 0.932 ± 0.001, macro-F1 0.950 ± 0.001
- Contrastive Encoder + kNN: accuracy 0.906 ± 0.004, macro-F1 0.933 ± 0.003

## C02 অচেনা ডিভাইস শনাক্ত (holdout ডিভাইস)
- Mahalanobis AUROC       : 0.845 ± 0.003
- LightGBM (max-prob) AUROC: 0.850 ± 0.000
- পরিচিত গ্রহণ হার         : 0.946 ± 0.005
- অচেনা ধরা পড়ার হার       : 0.312 ± 0.043

## C03 Autoencoder (স্বাভাবিক বনাম অ্যাটাক-ক্যাপচার)
- b8:27:eb:d7:50:f4: AUROC 0.822 ± 0.007, অ্যাটাক ধরা 0.640 ± 0.003, ভুল alarm 0.199 ± 0.037