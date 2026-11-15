"""存下 TOPOMA 在指定時間點的投影矩陣 O（給圖 3(c)(d)、圖 4 畫熱力圖用）。

做法：照 detect() 的迴圈再跑一次，在指定的時間點把當下的 O 複製一份存起來。
不修改 detector.py；最後檢查分數和 detect() 完全一樣，證明存下的 O 就是偵測時用的那個。

用法：
    # 合成資料：用 events.json 自動決定每個異常的「前」「後」時間點
    python -m src.save_operators --test data/synthetic/test.npz \
        --config configs/synthetic/config.json --events data/synthetic/events.json \
        --out result/operators_synthetic

    # 真實資料（例如 WADI）：給 --train 會照 main.py 做降採樣＋標準化；時間點自己指定
    python -m src.save_operators --train <train.npy> --test <test.npz> \
        --config config.json --times 1200 1205 --out result/operators_wadi

輸出（--out 資料夾）：
    operators.npz    times (k,)、operators (k, n, n) 移動平均後的 O（式 4，偵測真正用的）、
                     windows (k, n, n) 只用最近 M 筆算的 O（式 2，論文圖 3 畫的）、
                     scores (跑過的步數,)
    snapshots.json   設定、after_offset、每個異常的前後時間點
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.config import load_config
from src.step1 import load_array, prepare_data
from src.step2 import anomaly_score, projection_operator, update_operator


# ① 核心：照 detect() 的迴圈跑，在指定時間點存 O
def run_with_snapshots(x, detector, times):
    """回傳 (times, operators, windows, scores)。

    x：(時間, 感測器) 的資料，要和 detect() 收到的一模一樣（已經前處理好）。
    detector：TOPOMA 物件，只讀它的參數。
    times：要存 O 的時間點（index），可以亂序、可以重複，會自動排序去重。
    """
    x = np.asarray(x, dtype=np.float64)
    length, sensor_count = x.shape
    times = sorted({int(t) for t in times})
    if not times:
        raise ValueError("至少要給一個時間點")
    if times[0] < 0 or times[-1] >= length:
        raise ValueError(f"時間點要在 0 ~ {length - 1} 之間，收到 {times[0]} ~ {times[-1]}")
    wanted = set(times)
    last = times[-1]                       # 跑到最後一個要存的時間點就可以停

    average_operator = np.eye(sensor_count, dtype=np.float64)   # 和 detect() 一樣從 I 開始
    scores = np.empty(last + 1, dtype=np.float64)
    saved, saved_window = {}, {}
    for index in range(last + 1):
        # 以下三行和 detector.py 的 detect() 迴圈完全相同
        history = x[max(0, index - detector.history_size):index].T
        average_operator = update_operator(
            average_operator, history, detector.history_size, detector.alpha, detector.epsilon
        )
        scores[index] = anomaly_score(average_operator, x[index], detector.norm)
        # 多出來的只有這裡：如果是要的時間點，就複製一份存起來
        if index in wanted:
            saved[index] = average_operator.copy()
            saved_window[index] = window_operator(history, detector.epsilon)

    operators = np.stack([saved[t] for t in times])   # (k, 感測器數, 感測器數)
    windows = np.stack([saved_window[t] for t in times])
    return np.array(times), operators, windows, scores


def window_operator(history, epsilon):
    """式 (2)：只用這一段 history（最近 M 筆）算的 O，沒有和舊的做移動平均。

    就是 update_operator() 裡面的 current；t=0 沒有歷史 → I。
    """
    if history.shape[1] == 0:
        return np.eye(history.shape[0], dtype=np.float64)
    return projection_operator(history, epsilon)


# ② 檢查：分數要和 detect() 一樣
def check_against_detect(x, detector, scores):
    """回傳最大差距；不一致就報錯。

    TOPOMA 是「因果」的：第 t 步只用到 t 以前的資料，所以只跑前 len(scores) 步，
    分數會和跑完整份資料的前 len(scores) 步一模一樣。這樣檢查不用把整份資料跑完。
    """
    expected = detector.detect(x[: len(scores)]).scores
    diff = float(np.max(np.abs(expected - scores)))
    if not np.allclose(expected, scores, rtol=0.0, atol=1e-12):
        raise AssertionError(f"分數和 detect() 不一致，最大差距 {diff}")
    return diff


# ③ 從 events.json 決定每個異常的「前」「後」時間點
def event_pairs(events, after_offset, length):
    """前 = start；後 = start + after_offset。

    第 t 步的 O 是用 t 以前的 M 筆資料算的（不含 x_t），
    所以 t = start 的 O 只看過正常資料 →「異常前」。
    after_offset 預設 = M：t = start + M 時，O 的歷史視窗剛好是 [start, start+M)，
    全部在異常開始之後，而且一定包含異常的第一點 →「異常後」。
    所有異常都用同一個規則，事先定好，不挑最好看的。
    """
    pairs = []
    for ev in events:
        before, after = ev["start"], ev["start"] + after_offset
        if after >= length:
            raise ValueError(f"異常 #{ev['id']} 的「後」時間點 {after} 超出資料長度 {length}")
        pairs.append(dict(id=ev["id"], name=ev["name"], before=before, after=after))
    return pairs


# ④ 讀資料：有 --train 就照 main.py 前處理，沒有就直接用原始值（合成資料）
def load_input(args, downsample):
    test, labels = load_array(args.test)
    if args.train is None:
        return np.asarray(test, dtype=np.float64)
    train, _ = load_array(args.train)
    return prepare_data(train, test, labels, downsample=downsample).test


# ⑤ 主程式
def main():
    parser = argparse.ArgumentParser(description="Save TOPOMA operators O at chosen time steps")
    parser.add_argument("--test", type=Path, required=True, help="test 資料（npz 用 x、y）")
    parser.add_argument("--train", type=Path, default=None,
                        help="給了就照 main.py 做降採樣＋標準化；合成資料不用給")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--events", type=Path, default=None,
                        help="events.json，自動取每個異常的前後時間點")
    parser.add_argument("--times", type=int, nargs="*", default=[],
                        help="另外指定要存的時間點（降採樣之後的 index）")
    parser.add_argument("--after-offset", type=int, default=None,
                        help="「後」= start + 這個數，預設 = history_size (M)")
    parser.add_argument("--out", type=Path, default=Path("result/operators_synthetic"))
    args = parser.parse_args()
    if args.events is None and not args.times:
        parser.error("要給 --events 或 --times 至少一個")

    detector, downsample = load_config(args.config)
    x = load_input(args, downsample)
    after_offset = detector.history_size if args.after_offset is None else args.after_offset

    pairs = []
    if args.events is not None:
        events = json.loads(args.events.read_text(encoding="utf-8"))["events"]
        pairs = event_pairs(events, after_offset, len(x))
    times = list(args.times) + [t for p in pairs for t in (p["before"], p["after"])]

    times, operators, windows, scores = run_with_snapshots(x, detector, times)
    diff = check_against_detect(x, detector, scores)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "operators.npz", times=times, operators=operators,
             windows=windows, scores=scores)
    meta = dict(test=str(args.test), train=None if args.train is None else str(args.train),
                config=str(args.config), after_offset=after_offset,
                times=times.tolist(), pairs=pairs)
    (args.out / "snapshots.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"資料 {x.shape}，存了 {len(times)} 個 O，每個 {operators.shape[1]}×{operators.shape[2]}")
    print(f"檢查：和 detect() 的分數最大差距 {diff:.1e}（一致）")
    for p in pairs:
        print(f"  #{p['id']} {p['name']:<12} 前 t={p['before']:<5} 後 t={p['after']}")
    print("存到", args.out)


if __name__ == "__main__":
    main()
