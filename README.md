# IoT ডিভাইস ফিঙ্গারপ্রিন্ট: কাঁচা ডেটা থেকে ডেটাসেট ও মডেল (টেস্ট সংস্করণ)

উৎস ডেটা: `wireshark-data-visualizer/ThesisData/csv_files/` (প্রতি ডিভাইসের প্যাকেট-লেভেল CSV)।

## ইনস্টল (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## চালানো
```
python 01_make_dataset.py --data-dir "C:\path\to\ThesisData\csv_files"
python 02_train_models.py
```

## আউটপুট (`output/`)
| ফাইল | কী |
|---|---|
| `dataset_windows.csv` | **মূল ডেটাসেট**: প্রতি সারি = ৫ সেকেন্ডের উইন্ডো, ৩১টা ফিচার + লেবেল |
| `embeddings_dataset.csv` | Contrastive Encoder-এর বানানো ৬৪-মাত্রার fingerprint ডেটাসেট |
| `dataset_summary.txt` | ডিভাইস অনুযায়ী train/val/test উইন্ডো সংখ্যা |
| `results.md` / `results.json` | মডেলের ফলাফল |
| `embedding_tsne.png` | fingerprint-এর ছবি |

## `dataset_windows.csv`-এর গুরুত্বপূর্ণ কলাম
- `device_mac`: লেবেল (কোন ডিভাইস)
- `split`: `train` / `val` / `test`। প্রতিটা ফাইলে সময়ক্রমে ৬০/২০/২০ ভাগ, ভাগের সীমানায় ১টা করে উইন্ডো বাদ।
- `is_holdout_device`: ১ হলে ডিভাইসটা ট্রেনিংয়ে নেই, শুধু "অচেনা ডিভাইস" টেস্টের জন্য।
- `is_attack_capture`: ১ হলে ফাইলের নামে `attacksplug` বা `attck` আছে (নাম দেখে অনুমান, যাচাই করা নয়)।
- `use_for_id`: ১ হলে ডিভাইস চেনার কাজে ব্যবহারযোগ্য (কমপক্ষে ৫০টা স্বাভাবিক উইন্ডো আছে)।

## ফিচার
প্যাকেট সংখ্যা ও হার, সাইজের গড়/মান-বিচ্যুতি/min/max, IAT, TCP/UDP/non-IP অনুপাত, broadcast অনুপাত,
অনন্য গন্তব্য IP/পোর্ট/MAC, TTL ও window size, নির্দিষ্ট পোর্ট (80/443/53/1883/8883/123) অনুপাত।
IP, MAC ও Checksum ফিচার হিসেবে **নেওয়া হয়নি** (ডিভাইস মুখস্থ হয়ে leakage হত)।

## সীমাবদ্ধতা (জানা দরকার)
- বেশিরভাগ ডিভাইসের ক্যাপচার একটাই দিনের, তাই "দিনভিত্তিক ভাগ" সম্ভব হয়নি; সময়ক্রমে ভাগ করা হয়েছে।
- ডেটায় শুধু ডিভাইস থেকে বেরোনো প্যাকেট আছে (Source MAC = ডিভাইস)।
- ৫০টার কম উইন্ডো থাকা ডিভাইস (Surveillance Camera, Breast Cancer Detector, Baby Monitor, Smart Board, attacksplug) বাদ।
- অ্যাটাকের লেবেল শুধু ফাইলের নাম থেকে অনুমান করা; প্যাকেট-পর্যায়ে লেবেল নেই।
