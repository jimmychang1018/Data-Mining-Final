import argparse
import json
from pathlib import Path

import numpy as np

from src.analysis.operator_snapshots import run_with_snapshots
from src.step1.data import load_array, load_pair, prepare_data
from src.utils.config import load_config


def event_pairs(events, after_offset, length):
    pairs = []
    for ev in events:
        before, after = ev["start"], ev["start"] + after_offset
        if after >= length:
            raise ValueError(f"異常 #{ev['id']} 的「後」時間點 {after} 超出資料長度 {length}")
        pairs.append(dict(id=ev["id"], name=ev["name"], before=before, after=after))
    return pairs


def load_input(args, downsample):
    if args.train is None:
        return load_array(args.test)[0]
    train, test = load_pair(args.train, args.test)
    return prepare_data(train.values, test.values, test.labels, downsample=downsample).test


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
    parser.add_argument("--output-dir", "--out", type=Path, default=Path("result/operators_synthetic"))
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / "operators.npz", times=times, operators=operators,
             windows=windows, scores=scores)
    meta = dict(test=str(args.test), train=None if args.train is None else str(args.train),
                config=str(args.config), after_offset=after_offset,
                times=times.tolist(), pairs=pairs)
    (args.output_dir / "snapshots.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"資料 {x.shape}，存了 {len(times)} 個 O，每個 {operators.shape[1]}×{operators.shape[2]}")
    for p in pairs:
        print(f"  #{p['id']} {p['name']:<12} 前 t={p['before']:<5} 後 t={p['after']}")
    print("存到", args.output_dir)


if __name__ == "__main__":
    main()
