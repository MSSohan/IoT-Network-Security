# Step 1: Feature selection (MI + SHAP + ablation)

- 31 candidate features, 12 known devices, 3 seeds
- All decisions use the VAL split; TEST is reported once at the end.

## Ranking (top 15 of combined MI-rank and SHAP-rank)

| # | feature | group | MI | mean abs SHAP |
|---|---|---|---|---|
| 1 | win_mean | ip_tcp_hdr | 1.548 | 0.406 |
| 2 | win_std | ip_tcp_hdr | 1.462 | 0.516 |
| 3 | bytes_mean | pkt_size | 1.506 | 0.167 |
| 4 | iat_min | timing | 1.012 | 0.345 |
| 5 | bytes_max | pkt_size | 1.720 | 0.114 |
| 6 | ttl_mean | ip_tcp_hdr | 0.784 | 0.463 |
| 7 | bytes_std | pkt_size | 1.522 | 0.127 |
| 8 | bytes_min | pkt_size | 0.882 | 0.194 |
| 9 | frac_small_pkt | pkt_size | 1.044 | 0.137 |
| 10 | frac_port_mqtt | ports | 0.783 | 0.297 |
| 11 | frac_tcp | protocol | 0.846 | 0.150 |
| 12 | bytes_sum | volume | 1.441 | 0.091 |
| 13 | frac_broadcast | protocol | 0.754 | 0.211 |
| 14 | iat_max | timing | 0.912 | 0.053 |
| 15 | frac_port_dns | ports | 0.559 | 0.151 |

## Top-k curve (val macro-F1)

| k | val macro-F1 |
|---|---|
| 3 | 0.8410 |
| 5 | 0.9401 |
| 8 | 0.9724 |
| 10 | 0.9567 |
| 12 | 0.9852 |
| 15 | 0.9775 |
| 20 | 0.9882 |
| 25 | 0.9886 |
| 31 | 0.9855 |

Selected: top-12 features (smallest k within 0.005 of the best).

## Group ablation (val macro-F1; full set = 0.9879)

| group | #features | drop this group | change | only this group |
|---|---|---|---|---|
| volume | 3 | 0.9851 | -0.0029 | 0.6528 |
| pkt_size | 6 | 0.9649 | -0.0230 | 0.8083 |
| timing | 4 | 0.9579 | -0.0300 | 0.6696 |
| protocol | 4 | 0.9853 | -0.0026 | 0.4202 |
| destination | 3 | 0.9732 | -0.0148 | 0.3991 |
| ip_tcp_hdr | 4 | 0.8939 | -0.0940 | 0.8342 |
| ports | 7 | 0.9877 | -0.0003 | 0.4808 |

## Final test result (once)

- All 31 features: macro-F1 0.9763, accuracy 0.9724
- Selected 12 features: macro-F1 0.9821, accuracy 0.9826

Selected features: win_mean, win_std, bytes_mean, iat_min, bytes_max, ttl_mean, bytes_std, bytes_min, frac_small_pkt, frac_port_mqtt, frac_tcp, bytes_sum