# Step 6: MUD (RFC 8520 style) profile + signature check

Synthetic vendor profiles built from your own captures; the signature code is real (openssl CMS).
Thresholds: match >= 0.95 -> ACCEPT, match < 0.8 -> REJECT, otherwise ASK_ADMIN. Probation segment = 120 s of traffic.

## A) Signature tests

| case | decision | reason |
|---|---|---|
| genuine package | ACCEPT | signature valid, traffic matches the profile |
| tampered MUD file, original signature | REJECT | signature check failed (content digest mismatch: the MUD file was modified after signing) |
| tampered MUD file, re-signed by attacker CA | REJECT | signature check failed (signer certificate does not chain to the trusted vendor root CA) |

## B) Behaviour tests (signature valid, traffic compared with the profile)

Share of probation segments per decision, weighted by number of segments.

| traffic shown to the profile | device pairs | segments | ACCEPT | ASK_ADMIN | REJECT |
|---|---|---|---|---|---|
| the device itself (later 40% of its traffic) | 15 | 567 | 90.7% | 0.7% | 8.6% |
| another unit of the same device type | 20 | 157 | 91.1% | 0.0% | 8.9% |
| a device of a different type (impersonation) | 190 | 7781 | 7.7% | 0.4% | 92.0% |
| the attack capture of the same device | 1 | 22 | 100.0% | 0.0% | 0.0% |

## Genuine device, per device

| device | segments | ACCEPT | ASK_ADMIN | REJECT | rules in profile |
|---|---|---|---|---|---|
| AMCREST WIFI CAMERA BT (9c:8e:cd:1d:ab:9f) | 72 | 28% | 4% | 68% | 14 |
| Amazon Alexa Eco Dot 1 BT (1c:fe:2b:98:16:dd) | 71 | 100% | 0% | 0% | 13 |
| Amazon plug BT (b8:5f:98:d0:76:e6) | 4 | 100% | 0% | 0% | 2 |
| Atomic Coffee maker BT (68:57:2d:56:ac:47) | 110 | 100% | 0% | 0% | 5 |
| Gosund Bulb BT (c4:dd:57:13:07:c6) | 109 | 99% | 1% | 0% | 3 |
| LG SMART TV BT (ac:f1:08:4e:00:82) | 78 | 100% | 0% | 0% | 13 |
| att_sent_uprint_15_1 (84:f3:eb:0d:7f:2e) | 21 | 100% | 0% | 0% | 4 |
| att_sent_uprint_15_1 (9c:9c:1f:0c:88:68) | 6 | 100% | 0% | 0% | 4 |
| att_sent_uprint_dec_15_2 (b8:27:eb:d7:50:f4) | 14 | 100% | 0% | 0% | 5 |
| dec_8_sentry (50:02:91:c9:4b:b5) | 72 | 100% | 0% | 0% | 4 |
| smart_plug_software (3c:f8:62:d4:99:eb) | 2 | 100% | 0% | 0% | 6 |
| smart_plug_software (40:4c:ca:f9:83:fc) | 2 | 100% | 0% | 0% | 6 |
| uprint 30min (b8:27:eb:82:05:a1) | 6 | 100% | 0% | 0% | 5 |

No probation segment long enough (>= 20 IP packets) for: Netatmo Weather Station BT1, Netatmo Weather Station BT1.

Attack capture of att_sent_uprint_dec_15_2: 22 segments, ACCEPT 100%, ASK_ADMIN 0%, REJECT 0%, mean match 0.992