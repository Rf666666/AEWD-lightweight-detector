"""How much compute does a skipped frame actually save?

check_skip.py gave the accuracy side of the curve. This gives the other axis.

The model splits at exactly the point where caching happens. On a keyframe the
backbone runs and its output is cached; on a skipped frame that output is
warped forward and only the encoder and decoder run. So the saving per skipped
frame is the backbone's share, and the speed-up at interval d is

    cost(d) = backbone/d + encoder + decoder        relative to the full cost

Measured by running each stage under PyTorch's own FLOP counter, using the
same _run_backbone split the model already has, so the numbers match the real
boundary rather than a parameter-count guess.

CPU, seconds, nothing to disturb a training job.

    cd E:\\rf\\DEIM_2807636800
    python check_flops.py
"""
import argparse
import os

import torch
from torch.utils.flop_counter import FlopCounterMode


def stage_flops(fn):
    with FlopCounterMode(display=False) as f:
        with torch.no_grad():
            out = fn()
    return f.get_total_flops(), out


def main(a):
    from engine.core import YAMLConfig
    if not os.path.exists(a.config):
        raise SystemExit(f"找不到 {a.config}")
    print(f"=== 载入 {a.config} ===")
    cfg = YAMLConfig(a.config)
    model = cfg.model.eval()
    x = torch.randn(1, 3, a.size, a.size)

    if not hasattr(model, "_run_backbone"):
        raise SystemExit("模型没有 _run_backbone，说明 tasks.py 的改造没生效")

    print(f"\n=== 分段测 FLOPs（输入 1x3x{a.size}x{a.size}）===")
    fb, (xb, y) = stage_flops(lambda: model._run_backbone(x))

    def run_encoder():
        xx, yy = xb, list(y)
        for m in model.encoder.children():
            if m.f != -1:
                xx = yy[m.f] if isinstance(m.f, int) else \
                    [xx if j == -1 else yy[j] for j in m.f]
            xx = m(xx)
            yy.append(xx if m.i in model.save else None)
        return yy
    fe, yy = stage_flops(run_encoder)
    fd, _ = stage_flops(lambda: model.decoder([yy[j] for j in model.decoder.f], None))

    tot = fb + fe + fd
    print(f"  {'段':10s} {'GFLOPs':>10s} {'占比':>8s}   {'跳帧时还要跑吗':>14s}")
    print("  " + "-" * 56)
    for nm, v, need in (("backbone", fb, "否，用缓存"),
                        ("encoder", fe, "是"),
                        ("decoder", fd, "是")):
        print(f"  {nm:10s} {v/1e9:10.3f} {v/tot*100:7.1f}%   {need:>14s}")
    print(f"  {'合计':10s} {tot/1e9:10.3f} {100.0:7.1f}%")
    print(f"\n  （训练日志里报的是 {a.ref} GFLOPs，口径不同属正常，"
          f"下面只用比例）")

    print("\n=== 跳帧的算力收益 ===")
    keep = (fe + fd) / tot
    print(f"  {'δ':>4s} {'backbone调用':>12s} {'相对算力':>9s} {'加速比':>8s}"
          f"   {'IoU>0.5':>8s} {'IoU>0.75':>9s}")
    print("  " + "-" * 62)
    acc = {1: (96.1, 86.3), 3: (94.5, 82.6), 5: (92.9, 81.2),
           10: (91.5, 75.8), 20: (87.4, 69.3)}
    for d in (1, 3, 5, 10, 20):
        cost = (fb / d + fe + fd) / tot
        r50, r75 = acc.get(d, (None, None))
        s1 = f"{r50:7.1f}%" if r50 else "       -"
        s2 = f"{r75:8.1f}%" if r75 else "        -"
        print(f"  {d:4d} {100.0/d:11.1f}% {cost*100:8.1f}% {1/cost:7.2f}x"
              f"   {s1} {s2}")
    print(f"\n  跳帧再多，算力也降不到 {keep*100:.1f}% 以下，"
          f"因为 encoder 和 decoder 每帧都要跑。")
    print(f"  理论上限 {1/keep:.2f}x。")

    if keep > 0.6:
        print("\n  ★ backbone 占比偏低，跳帧省不下多少。")
        print("    考虑把缓存点往后挪到 encoder 输出，那样跳帧时只跑 decoder：")
        print(f"    那种方案的上限是 {tot/fd:.2f}x。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config",
                    default="configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--ref", default="9.0972")
    main(ap.parse_args())
