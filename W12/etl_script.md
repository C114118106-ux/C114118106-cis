
# TODO 逐欄檢查：每一欄都看過缺值、型別、格式、範圍、唯一性、類別是否一致。
#      檢查結果寫進 decision_log.md 第一張表——檢查過但不需要處理的欄位也要列。
# TODO 依 decision_log.md 訂的規則逐欄處理。
#      有排除或隔離資料列的話，要印出筆數與原因，不要「安靜地」丟掉。

# 輸出檔案必須包含 ID, PAY_0, default（系統會檢查），
# 其他欄位也要留著（不要整欄刪掉）；各欄的型別與範圍要符合「欄位規格」檔。

# 固定 seed，任何隨機步驟都要用它，確保可重現
import numpy as np
import pandas as pd


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# 全部先讀成字串，保留 late、n/a、NULL 和 ?? 等原始值。
df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)
required_columns = {"ID", "AGE", "MARITAL_STATUS", "PAY_0", "BILL_AMT1", "signup_at", "default"}
missing_columns = sorted(required_columns.difference(df.columns))
if missing_columns:
    raise ValueError(f"輸入 CSV 缺少必要欄位：{', '.join(missing_columns)}")

rows_before = len(df)
print("處理前總列數：", rows_before)

# 1. 排除空白 ID，保留原始資料列號以便填寫轉換報告。
blank_id = df["ID"].str.strip().eq("")
excluded_blank = df.loc[blank_id]
df = df.loc[~blank_id].copy()
print("ID 空白，排除：", len(excluded_blank), "列")

# 2. 完全相同的整列只留第一筆。相同 ID 但內容不同時，停下來確認。
duplicate = df.duplicated(keep="first")
quarantined_dup = df.loc[duplicate]
df = df.loc[~duplicate].copy()
print("整列重複，隔離：", len(quarantined_dup), "列")

print("ID 空白的原始資料列號（表頭不計）：", (excluded_blank.index + 1).tolist())
print("被隔離的重複 ID：", sorted(quarantined_dup["ID"].tolist()))

id_values = df["ID"].str.strip()
conflicting_ids = id_values.loc[id_values.duplicated(keep=False)].unique()
if len(conflicting_ids) > 0:
    raise ValueError(f"仍有 ID 重複但整列內容不同，請先確認：{', '.join(sorted(conflicting_ids))}")

# 3. AGE 的 -1、unknown 和空白視為缺值。
age = df["AGE"].str.strip().str.lower()
df["AGE"] = pd.to_numeric(age.replace({"-1": pd.NA, "unknown": pd.NA, "": pd.NA}), errors="coerce")

# 4. MARITAL_STATUS 的 ??、NULL 和空白視為缺值。
marital_status = df["MARITAL_STATUS"].str.strip()
df["MARITAL_STATUS"] = marital_status.mask(marital_status.str.upper().isin(["??", "NULL", ""]))

# 5. PAY_0 保留 -2、-1、0 等有效代碼。late 的逾期月數不明，留為缺值。
pay_0 = df["PAY_0"].str.strip().str.lower().replace({"late": pd.NA})
df["PAY_0"] = pd.to_numeric(pay_0, errors="coerce")

# 6. BILL_AMT1 空白代表尚未出帳，填 0。n/a 代表未知，留為缺值。
bill_amt1 = df["BILL_AMT1"].str.strip().str.lower().replace({"": "0", "n/a": pd.NA})
df["BILL_AMT1"] = pd.to_numeric(bill_amt1, errors="coerce")

# 7. signup_at 統一成 ISO 8601 的 UTC 時間。
def to_utc(value):
    value = value.strip()
    if not value or value.lower() == "not-a-date":
        return ""

    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", value):
        # 截圖右側被裁切。這裡將舊系統的美式日期視為台灣當地午夜。
        timestamp = pd.to_datetime(value, format="%m/%d/%Y", errors="coerce")
        if pd.isna(timestamp):
            return ""
        timestamp = timestamp.tz_localize("Asia/Taipei").tz_convert("UTC")
    else:
        # 有 +08:00 等時區偏移就換算，未標時區的網路申請時間視為 UTC。
        timestamp = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(timestamp):
            return ""

    return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")


df["signup_at"] = df["signup_at"].apply(to_utc)

# 8. default 是結果欄位。LEAK_FUTURE_DEFAULT 若存在，保留在清洗結果供核對。
# LEAK_FUTURE_DEFAULT 在結果發生後才回填，後續建模時不可當作輸入特徵。

print("處理後總列數：", len(df))
key_columns = ["ID", "PAY_0", "default"]
missing_key = df[key_columns].replace(r"^\s*$", np.nan, regex=True).isna().any(axis=1)
if len(df):
    print(f"missing_rate（ID、PAY_0、default 任一欄缺值）＝ {missing_key.mean():.2%}")
    for column in df.columns:
        missing_ratio = df[column].replace(r"^\s*$", np.nan, regex=True).isna().mean()
        print(f"  {column} 空值比例：{missing_ratio:.2%}")
else:
    print("清理後沒有資料列，無法計算空值比例。")

df.to_csv("credit-clean.csv", index=False)
print("已輸出 credit-clean.csv")
