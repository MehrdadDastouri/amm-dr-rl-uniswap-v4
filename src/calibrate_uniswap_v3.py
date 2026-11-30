import json
import math
import pathlib
import subprocess
import time
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

RPCS = [
    "https://ethereum-rpc.publicnode.com",
    "https://eth.drpc.org",
    "https://1rpc.io/eth",
    "https://eth.llamarpc.com",
    "https://eth.meowrpc.com",
    "https://ethereum.blockpi.network/v1/rpc/public",
]
BLOCKSCOUT_API = "https://eth.blockscout.com/api"
POOL_5BP = "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"
POOL_30BP = "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8"
SWAP_TOPIC0 = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"

# Known anchor from prior run: 2024-04-08 00:00:00 UTC -> block 19,607,242
ANCHOR_TS, ANCHOR_BLK = 1712534400, 19_607_242

WINDOWS = [
    ("2024-04-08 00:00:00+00:00", "2024-04-08 12:00:00+00:00", "2024-04"),
    ("2024-04-22 12:00:00+00:00", "2024-04-23 00:00:00+00:00", "2024-04"),
    ("2024-05-06 00:00:00+00:00", "2024-05-06 12:00:00+00:00", "2024-05"),
    ("2024-05-20 12:00:00+00:00", "2024-05-21 00:00:00+00:00", "2024-05"),
    ("2024-06-07 00:00:00+00:00", "2024-06-07 12:00:00+00:00", "2024-06"),
    ("2024-06-21 12:00:00+00:00", "2024-06-22 00:00:00+00:00", "2024-06"),
    ("2024-07-08 00:00:00+00:00", "2024-07-08 12:00:00+00:00", "2024-07"),
    ("2024-07-22 12:00:00+00:00", "2024-07-23 00:00:00+00:00", "2024-07"),
]

CACHE_DIR = pathlib.Path("data/uniswap_v3_cache")
MON_DIR = pathlib.Path("data/monthly")
OUT_JSON = pathlib.Path("results/uniswap_v3_calibration.json")
OUT_SWAPS = pathlib.Path("data/uniswap_v3_ethusdc_swaps_sample.parquet")


def copy_clipboard(text: str):
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=text.encode("utf-8"), check=True,
    )


def json_rpc_single(url: str, method: str, params: list, timeout: int = 25):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    if "error" in data:
        raise RuntimeError(str(data["error"]))
    return data["result"]


def blockscout_logs(b0: int, b1: int, pool: str, timeout: int = 30) -> list:
    qs = urllib.parse.urlencode({
        "module": "logs",
        "action": "getLogs",
        "fromBlock": b0,
        "toBlock": b1,
        "address": pool,
        "topic0": SWAP_TOPIC0,
    })
    req = urllib.request.Request(f"{BLOCKSCOUT_API}?{qs}", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    if str(data.get("status")) == "1":
        return data.get("result", [])
    msg = str(data.get("message", ""))
    if "no records" in msg.lower() or data.get("result") == []:
        return []
    raise RuntimeError(f"Blockscout: {msg} / {str(data.get('result'))[:80]}")


def probe_backends():
    print("=== Probing Free Archive Log Backends (20-block test) ===")
    diag, working_logs, working_blk = [], [], []
    test_filter = [{"fromBlock": hex(ANCHOR_BLK), "toBlock": hex(ANCHOR_BLK + 20),
                    "address": POOL_5BP, "topics": [SWAP_TOPIC0]}]
    for url in RPCS:
        try:
            r = json_rpc_single(url, "eth_getBlockByNumber", [hex(ANCHOR_BLK), False], timeout=12)
            if r and "timestamp" in r:
                working_blk.append(url)
        except Exception:
            pass
        try:
            logs = json_rpc_single(url, "eth_getLogs", test_filter, timeout=15)
            msg = f"  [OK]   RPC {url} -> {len(logs)} swaps"
            print(msg)
            diag.append(msg)
            working_logs.append(("rpc", url))
        except Exception as e:
            msg = f"  [FAIL] RPC {url} -> {str(e)[:110]}"
            print(msg)
            diag.append(msg)

    try:
        logs = blockscout_logs(ANCHOR_BLK, ANCHOR_BLK + 20, POOL_5BP, timeout=15)
        msg = f"  [OK]   REST {BLOCKSCOUT_API} -> {len(logs)} swaps"
        print(msg)
        diag.append(msg)
        working_logs.append(("blockscout", BLOCKSCOUT_API))
    except Exception as e:
        msg = f"  [FAIL] REST {BLOCKSCOUT_API} -> {str(e)[:110]}"
        print(msg)
        diag.append(msg)

    return working_blk, working_logs, diag


def get_block_ts(blk: int, blk_rpcs: list) -> int:
    for attempt in range(len(blk_rpcs) * 2):
        url = blk_rpcs[attempt % len(blk_rpcs)]
        try:
            res = json_rpc_single(url, "eth_getBlockByNumber", [hex(blk), False], timeout=15)
            return int(res["timestamp"], 16)
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Failed to get timestamp for block {blk}")


def find_block_by_ts(target_ts: int, blk_rpcs: list) -> tuple[int, int]:
    est = ANCHOR_BLK + int((target_ts - ANCHOR_TS) / 12.06)
    lo, hi = est - 5000, est + 5000
    while lo < hi:
        mid = (lo + hi) // 2
        if get_block_ts(mid, blk_rpcs) < target_ts:
            lo = mid + 1
        else:
            hi = mid
    return lo, get_block_ts(lo, blk_rpcs)


def fetch_pool_logs(b0: int, b1: int, pool: str, backends: list) -> list:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    chunks = [(c, min(c + 74, b1)) for c in range(b0, b1 + 1, 75)]
    t0 = time.time()

    def _one(idx_rng):
        idx, (s, e) = idx_rng
        for attempt in range(6):
            kind, url = backends[(idx + attempt) % len(backends)]
            try:
                if kind == "rpc":
                    return json_rpc_single(url, "eth_getLogs", [{
                        "fromBlock": hex(s), "toBlock": hex(e),
                        "address": pool, "topics": [SWAP_TOPIC0],
                    }], timeout=20)
                else:
                    return blockscout_logs(s, e, pool, timeout=20)
            except Exception:
                time.sleep(0.4 * (attempt + 1))
        # Final fallback: split 75-block chunk in half
        mid = (s + e) // 2
        if mid > s:
            return _one((idx, (s, mid))) + _one((idx + 1, (mid + 1, e)))
        raise RuntimeError(f"Failed logs for {pool} at {s}..{e}")

    out, done = [], 0
    tag = "5bp " if pool == POOL_5BP else "30bp"
    with ThreadPoolExecutor(max_workers=max(1, len(backends))) as ex:
        futs = [ex.submit(_one, item) for item in enumerate(chunks)]
        for f in as_completed(futs):
            out.extend(f.result())
            done += 1
            if done % 8 == 0 or done == len(chunks):
                print(f"    [{tag}] {done}/{len(chunks)} chunks ({done*100//len(chunks)}%) | {time.time()-t0:.1f}s", flush=True)
    out.sort(key=lambda x: int(x["blockNumber"], 16))
    return out


def to_int256(h: str) -> int:
    v = int(h, 16)
    return v - (1 << 256) if v >= (1 << 255) else v


def fetch_window(idx: int, t_start_s: str, t_end_s: str, ym: str, blk_rpcs: list, log_backends: list) -> pd.DataFrame:
    cache_p = CACHE_DIR / f"win_{idx:02d}_{ym}.parquet"
    if cache_p.exists():
        print(f"  [SKIP] win {idx:02d} ({ym}) cached")
        return pd.read_parquet(cache_p)

    ts0 = int(pd.Timestamp(t_start_s).timestamp())
    ts1 = int(pd.Timestamp(t_end_s).timestamp())
    b0, bt0 = find_block_by_ts(ts0, blk_rpcs)
    b1, bt1 = find_block_by_ts(ts1, blk_rpcs)
    print(f"  [FETCH] win {idx:02d} ({t_start_s[:16]}): blocks {b0:,}..{b1:,} ({b1 - b0 + 1:,} blocks)")

    rows = []
    for tier, pool in [(5, POOL_5BP), (30, POOL_30BP)]:
        logs = fetch_pool_logs(b0, b1, pool, log_backends)
        for lg in logs:
            bnum = int(lg["blockNumber"], 16)
            raw = lg["data"][2:]
            if len(raw) < 320:
                continue
            amt0 = to_int256(raw[0:64]) / 1e6
            amt1 = to_int256(raw[64:128]) / 1e18
            if amt1 == 0 or amt0 == 0:
                continue
            sqrt_p = int(raw[128:192], 16) / (2**96)
            liq = int(raw[192:256], 16) / 1e12
            if sqrt_p <= 0 or liq <= 0:
                continue
            pool_price = 1e12 / (sqrt_p * sqrt_p)
            exec_price = abs(amt0) / abs(amt1)
            if "timeStamp" in lg and lg["timeStamp"]:
                est_ts = int(lg["timeStamp"], 16) if str(lg["timeStamp"]).startswith("0x") else int(lg["timeStamp"])
            else:
                frac = (bnum - b0) / max(1, b1 - b0)
                est_ts = int(round(bt0 + frac * (bt1 - bt0)))
            rows.append({
                "win": idx, "ym": ym, "block": bnum, "ts": est_ts,
                "tier_bps": tier, "vol_usdc": abs(amt0),
                "direction": 1 if amt1 < 0 else -1,
                "exec_price": exec_price, "pool_price": pool_price,
                "v_virt_usdc": 2.0 * liq * math.sqrt(pool_price),
                "win_blocks": int(b1 - b0 + 1),
            })

    df = pd.DataFrame(rows)
    df.to_parquet(cache_p, index=False)
    print(f"  [SAVED] win {idx:02d}: {len(df):,} swaps (5bp={(df['tier_bps']==5).sum():,}, 30bp={(df['tier_bps']==30).sum():,})")
    return df


def main():
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blk_rpcs, log_backends, diag = probe_backends()
    if not log_backends or not blk_rpcs:
        rep = "=== BACKEND PROBE FAILED ===\n" + "\n".join(diag)
        print("\n" + rep)
        copy_clipboard(rep)
        print("\n>>> DIAGNOSTIC COPIED TO CLIPBOARD — Just press Ctrl+V <<<")
        return

    print(f"\n=== Fetching 8x12h Mainnet Uniswap v3 Swaps ({len(log_backends)} working backends) ===")
    parts = [fetch_window(i, s, e, ym, blk_rpcs, log_backends) for i, (s, e, ym) in enumerate(WINDOWS)]
    swaps = pd.concat(parts, ignore_index=True)

    print("\n=== Aligning Swaps with Local Binance 1s Spot Prices (60s Markout) ===")
    cex_cache = {}
    for ym in sorted(swaps["ym"].unique()):
        c = pd.read_parquet(MON_DIR / f"ETHUSDC_1s_{ym}.parquet")
        ts_sec = (c.index.astype("int64") // 10**9).to_numpy()
        cex_cache[ym] = (ts_sec, c["close"].to_numpy(dtype=np.float64))

    p_cex_0 = np.empty(len(swaps), dtype=np.float64)
    p_cex_60 = np.empty(len(swaps), dtype=np.float64)
    for ym, grp in swaps.groupby("ym"):
        ts_arr, px_arr = cex_cache[ym]
        idx_pos = grp.index.to_numpy()
        t_swap = grp["ts"].to_numpy()
        p_cex_0[idx_pos] = px_arr[np.clip(np.searchsorted(ts_arr, t_swap), 0, len(px_arr) - 1)]
        p_cex_60[idx_pos] = px_arr[np.clip(np.searchsorted(ts_arr, t_swap + 60), 0, len(px_arr) - 1)]

    swaps["p_cex_0"] = p_cex_0
    swaps["p_cex_60"] = p_cex_60
    swaps = swaps[(swaps["vol_usdc"] >= 5.0) & (np.abs(swaps["exec_price"] / swaps["p_cex_0"] - 1.0) < 0.05)].copy()
    swaps["markout_60s_bps"] = swaps["direction"] * (swaps["p_cex_60"] - swaps["exec_price"]) / swaps["exec_price"] * 1e4
    swaps["is_informed"] = swaps["markout_60s_bps"] > 0.0
    swaps.to_parquet(OUT_SWAPS, index=False)

    total_blocks = int(swaps.groupby("win")["win_blocks"].first().sum())
    summary = {"total_blocks_sampled": total_blocks, "total_swaps": int(len(swaps)), "pools": {}}
    lines = [
        "=== EMPIRICAL UNISWAP V3 ETH/USDC CALIBRATION (ETHEREUM MAINNET, APR-JUL 2024) ===",
        f"Sampled Windows : {len(WINDOWS)} x 12h = {total_blocks:,} mainnet blocks | Total Swaps: {len(swaps):,}",
        "",
        "Tier   | Swaps   | Retail% | TotalVol($M) | RetailVol($M) | Med V_virt($M) | Retail/Blk($) | V0_RATIO(ret/Vvirt) | MeanMarkout(bp)",
        "-" * 130,
    ]
    for tier in [5, 30]:
        sub = swaps[swaps["tier_bps"] == tier]
        ret = sub[~sub["is_informed"]]
        tot_v, ret_v = float(sub["vol_usdc"].sum()), float(ret["vol_usdc"].sum())
        med_vvirt = float(sub["v_virt_usdc"].median())
        ret_per_blk = ret_v / total_blocks
        v0_ratio = ret_per_blk / med_vvirt
        ret_share = (ret_v / tot_v * 100.0) if tot_v > 0 else 0.0
        mean_mo = float(sub["markout_60s_bps"].mean())
        summary["pools"][f"{tier}bp"] = {
            "swaps": int(len(sub)), "retail_swaps": int(len(ret)),
            "retail_swap_arrival_per_block": round(len(ret) / total_blocks, 4),
            "retail_vol_share_pct": round(ret_share, 2),
            "total_vol_usdc": round(tot_v, 2), "retail_vol_usdc": round(ret_v, 2),
            "median_retail_swap_usdc": round(float(ret["vol_usdc"].median()), 2),
            "median_v_virt_usdc": round(med_vvirt, 2),
            "retail_vol_per_block_usdc": round(ret_per_blk, 2),
            "v0_ratio": v0_ratio, "mean_markout_60s_bps": round(mean_mo, 3),
        }
        lines.append(
            f"{tier:2d} bps | {len(sub):7,d} | {ret_share:6.2f}% | {tot_v/1e6:12.2f} | {ret_v/1e6:13.2f} | "
            f"{med_vvirt/1e6:14.2f} | {ret_per_blk:13.2f} | {v0_ratio:19.2e} | {mean_mo:15.3f}"
        )

    p5, p30 = summary["pools"]["5bp"], summary["pools"]["30bp"]
    df_fee = 0.0025
    eta_raw = math.log(max(p5["retail_vol_usdc"], 1.0) / max(p30["retail_vol_usdc"], 1.0)) / df_fee
    eta_norm = math.log(max(p5["v0_ratio"], 1e-12) / max(p30["v0_ratio"], 1e-12)) / df_fee
    summary["implied_eta_raw_retail_vol"] = round(eta_raw, 1)
    summary["implied_eta_liquidity_normalized"] = round(eta_norm, 1)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines.extend([
        "-" * 130,
        f"Implied Retail Fee Elasticity η (raw retail vol ratio 5bp vs 30bp)     : {eta_raw:.1f}",
        f"Implied Retail Fee Elasticity η (V_virt-normalized ratio 5bp vs 30bp)  : {eta_norm:.1f}",
        f"Saved JSON -> {OUT_JSON} | Swaps -> {OUT_SWAPS} | Elapsed: {time.time() - t0:.1f}s",
    ])
    report = "\n".join(lines)
    print("\n" + report)
    copy_clipboard(report)
    print("\n>>> COPIED TO CLIPBOARD — Just press Ctrl+V <<<")


if __name__ == "__main__":
    main()
