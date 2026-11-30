import io
import pathlib
import subprocess
import time
import urllib.request
import zipfile
import numpy as np
import pandas as pd

MONTHS = ["2024-04", "2024-05", "2024-06", "2024-07", "2024-08", "2024-09"]
BASE_URL = "https://data.binance.vision/data/spot/monthly/klines/ETHUSDC/1s"
RAW_DIR = pathlib.Path("data/raw")
MON_DIR = pathlib.Path("data/monthly")
OUT_12S = pathlib.Path("data/ETHUSDC_12s_6m_2024_04_09.parquet")

COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_vol"]


def download_with_retry(url: str, dest: pathlib.Path, retries: int = 4):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  [SKIP] {dest.name} already downloaded ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(".zip.part")
    for attempt in range(1, retries + 1):
        try:
            print(f"  [DL {attempt}/{retries}] {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                while chunk := resp.read(1024 * 512):
                    f.write(chunk)
            tmp.rename(dest)
            print(f"  [OK] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as e:
            print(f"  [WARN] attempt {attempt} failed: {e}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts")


def process_month(ym: str):
    p12 = MON_DIR / f"ETHUSDC_12s_{ym}.parquet"
    p2 = MON_DIR / f"ETHUSDC_2s_{ym}.parquet"
    p1 = MON_DIR / f"ETHUSDC_1s_{ym}.parquet"
    if p12.exists() and p2.exists() and p1.exists():
        print(f"[SKIP] {ym} already resampled (12s/2s/1s)")
        return

    zpath = RAW_DIR / f"ETHUSDC-1s-{ym}.zip"
    download_with_retry(f"{BASE_URL}/ETHUSDC-1s-{ym}.zip", zpath)

    print(f"  [PARSE] {zpath.name} ...")
    with zipfile.ZipFile(zpath) as z:
        csv_name = z.namelist()[0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, header=None, usecols=list(range(8)), names=COLS)

    # Handle ms vs us timestamps safely
    ts_unit = "us" if df["open_time"].iloc[0] > 10**14 else "ms"
    df["ts"] = pd.to_datetime(df["open_time"], unit=ts_unit, utc=True)
    df = df.set_index("ts")[["open", "high", "low", "close", "volume", "quote_vol"]].astype(np.float64)
    df = df.sort_index()

    # Save 1s compactly
    df[["close", "quote_vol"]].astype(np.float32).to_parquet(p1)

    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_vol": "sum"}
    for freq, out_p in [("2s", p2), ("12s", p12)]:
        res = df.resample(freq).agg(agg).ffill()
        res.to_parquet(out_p)
    print(f"  [SAVED] {ym}: 1s={len(df):,} | 12s={len(pd.read_parquet(p12)):,}")


def main():
    t0 = time.time()
    for ym in MONTHS:
        print(f"\n=== Processing {ym} ===")
        process_month(ym)

    # Merge 6-month 12s master dataset
    dfs = []
    stats_lines = [
        "=== 6-MONTH ETHUSDC (2024-04 to 2024-09) DATASET READY ===",
        f"Master 12s File: {OUT_12S}",
        "\nMonth    | 12s Blocks | Min($)   | Max($)   | Ann.Vol(%) | Max12sJump(bp)",
        "-" * 74,
    ]
    for ym in MONTHS:
        d = pd.read_parquet(MON_DIR / f"ETHUSDC_12s_{ym}.parquet")
        dfs.append(d)
        rets = np.log(d["close"] / d["close"].shift(1)).dropna()
        ann_vol = rets.std() * np.sqrt(365 * 24 * 300) * 100
        max_jp = rets.abs().max() * 1e4
        stats_lines.append(
            f"{ym:8s} | {len(d):10,d} | {d['close'].min():8.2f} | {d['close'].max():8.2f} | {ann_vol:10.2f} | {max_jp:14.1f}"
        )

    full = pd.concat(dfs).sort_index()
    full.to_parquet(OUT_12S)
    stats_lines.append("-" * 74)
    stats_lines.append(f"TOTAL    | {len(full):10,d} blocks | Elapsed: {time.time() - t0:.1f}s")
    stats_lines.append(f"Disk     : 12s master = {OUT_12S.stat().st_size / 1e6:.1f} MB | Monthly 1s/2s/12s in data/monthly/")

    report = "\n".join(stats_lines)
    print("\n" + report)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=report.encode("utf-8"), check=True,
    )
    print("\n>>> COPIED TO CLIPBOARD — Just press Ctrl+V <<<")


if __name__ == "__main__":
    main()
