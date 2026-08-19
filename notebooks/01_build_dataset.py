import pandas as pd 
YEAR = "2015"
ORIG_PATH = f"data/raw/sample_{YEAR}/sample_orig_{YEAR}.txt"
PERF_PATH = f"data/raw/sample_{YEAR}/sample_perf_{YEAR}.txt"
OUT_PATH  = f"data/interim/model_df_{YEAR}.parquet"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

with open("data/raw/origination_data_file_header.txt", "r") as f:
    cols=f.read().strip().split("|")


orig=pd.read_csv(ORIG_PATH, header=None, names=cols, sep="|", dtype=str)
print(orig.shape)
#print(orig.head())

#print((orig["CLASSIC FICO"]=="9999").sum())
#print((orig["ORIGINAL DEBT-TO-INCOME (DTI) RATIO"]=="999").sum())

#print(orig.isna().sum())

sentinels = {
    "CLASSIC FICO": "9999",
    "ORIGINAL DEBT-TO-INCOME (DTI) RATIO": "999",
    "MORTGAGE INSURANCE PERCENTAGE (MI %)": "999",
    "NUMBER OF BORROWERS": "99",
    "ORIGINAL LOAN-TO-VALUE (LTV)": "999",
    "NUMBER OF UNITS": "99",
    "ORIGINAL COMBINED LOAN-TO-VALUE (CLTV)": "999"

}
#for key, value in sentinels.items():
#    print(key,(orig[key]==value).sum())

orig=orig.drop(columns=['PRE-HARP LOAN SEQUENCE NUMBER', 'SPECIAL ELIGIBILITY PROGRAM','VANTAGESCORE 4.0'])
print(orig.shape)

for key,value in sentinels.items():
    orig[key]=orig[key].replace(value, pd.NA)
#print(orig.isna().sum())

NUMERICAL_COLS=["CLASSIC FICO",
                   "MORTGAGE INSURANCE PERCENTAGE (MI %)", 
                   "NUMBER OF UNITS",
                   "ORIGINAL COMBINED LOAN-TO-VALUE (CLTV)",
                   "ORIGINAL DEBT-TO-INCOME (DTI) RATIO", 
                   "ORIGINAL UPB", "ORIGINAL LOAN-TO-VALUE (LTV)", 
                   "ORIGINAL INTEREST RATE", 
                   "ORIGINAL LOAN TERM", 
                   "NUMBER OF BORROWERS"]
for i in NUMERICAL_COLS:
    orig[i]=pd.to_numeric(orig[i])
#print(orig.dtypes)

print() 
#print(orig.describe())

print()
print()

with open ("data/raw/performance_data_file_header.txt", "r")as f:
    perf_cols=f.read().strip().split("|")
print(len(perf_cols))


PERF_KEEP=["LOAN IDENTIFIER","PERIOD","CURRENT LOAN DELINQUENCY STATUS","LOAN AGE","ZERO BALANCE CODE","ZERO BALANCE EFFECTIVE DATE"]


perf=pd.read_csv(PERF_PATH, header=None, names=perf_cols, sep="|", dtype=str,usecols=PERF_KEEP)

#print(perf.head(20))
print()
print(perf.shape)

print(perf[PERF_KEEP].tail(5))
print()
print(perf[perf["ZERO BALANCE CODE"].notna()][PERF_KEEP])

print()

print(perf["CURRENT LOAN DELINQUENCY STATUS"].value_counts())
print()

print(perf[perf["CURRENT LOAN DELINQUENCY STATUS"]=="17"][PERF_KEEP])

print()
print()

perf["delq_num"]=pd.to_numeric(perf["CURRENT LOAN DELINQUENCY STATUS"], errors="coerce")
print(perf["delq_num"].max())
print((perf["delq_num"]>=6).sum())


worst_delq=perf.groupby("LOAN IDENTIFIER")["delq_num"].max()
print(worst_delq.shape)
#print(worst_delq.loc["F07Q10000581"])

ever_d180=worst_delq>=6
print(ever_d180.sum())
print(ever_d180.sum()/50000)

print()

perf["is_credit_event"]=perf["ZERO BALANCE CODE"].isin(["02","03","09"])
ended_bad=perf.groupby("LOAN IDENTIFIER")["is_credit_event"].max()
print(ended_bad.sum())
print()

defaulted=ever_d180 | ended_bad
print(defaulted.sum())
print(defaulted.sum()/50000)

print()

perf["loan_age"]=pd.to_numeric(perf["LOAN AGE"], errors="coerce")
months_observed=perf.groupby("LOAN IDENTIFIER")["loan_age"].max()

print(months_observed.describe())

print(((months_observed < 24) & (~defaulted)).sum())

perf_24=perf[perf["loan_age"]<=24] 
print(perf_24.shape)
print()

worst_delq_24=perf_24.groupby("LOAN IDENTIFIER")["delq_num"].max()
ended_bad_24=perf_24.groupby("LOAN IDENTIFIER")["is_credit_event"].max()
defaulted_24=(worst_delq_24>=6) | ended_bad_24
print(defaulted_24.sum())
print(defaulted_24.sum()/len(defaulted_24))

perf_36=perf[perf["loan_age"]<=36] 
print(perf_36.shape)
print()

worst_delq_36=perf_36.groupby("LOAN IDENTIFIER")["delq_num"].max()
ended_bad_36=perf_36.groupby("LOAN IDENTIFIER")["is_credit_event"].max()
defaulted_36=(worst_delq_36>=6) | ended_bad_36
print(defaulted_36.sum())
print(defaulted_36.sum()/len(defaulted_36))

print(((months_observed < 36) & (~defaulted_36)).sum())

keep=(months_observed >= 36) | defaulted_36
print(keep.sum())
print()

label=defaulted_36[keep]
print(label.shape)
print(label.sum())

print(keep.sum())
print(keep.isna().sum())
print(defaulted_36.isna().sum())

print(defaulted_36.shape)
print(keep.shape)


orig=orig.set_index("LOAN IDENTIFIER")
print(orig.shape)
print(orig.index[:5])

orig["defaulted"] = label
model_df = orig.dropna(subset=["defaulted"])

print(model_df.shape)

print(model_df["defaulted"].mean())
#print(model_df.loc["F07Q10000581", "defaulted"])

model_df.to_parquet(OUT_PATH)
 