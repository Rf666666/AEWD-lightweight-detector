"""
推理速度实测：延迟与 FPS

必须在 DEIM 代码库根目录下运行，否则 engine.core 导不进来，配置文件的
相对路径也找不到。

    cd E:\\rf\\DEIM_2807636800

本文模型（配置已是 DySample + CoordAtt 状态时）
    python bench_fps.py --name Ours

DEIM-N 基线（把 --config 换成基线那份配置）
    python bench_fps.py --name DEIM-N ^
        --config configs/deim_dfine/deim_hgnetv2_n_coco.yml ^
        --ckpt outputs/rf_deim_hgnetv2_n_AEWD_4/best_stg2.pth

CPU 一组（可选，一行切换，用来佐证受限算力下的表现）
    python bench_fps.py --name Ours --device cpu

结果追加写入 result_fps.txt，跑几次就攒几行，最后一起看。

注意：fig10.py 的用法说明里写了，四个消融变体共用同一份
rf_deim_dfine_hgnetv2_n_mg.yml，靠手工切换配置来对应不同权重。所以测消融
变体时，配置文件要先切到对应状态，否则加载的结构和权重对不上。
"""

import argparse
import os
import platform
import statistics
import sys
import time

try:
    import torch
except ImportError:
    print("没有 torch，请在训练用的那个环境里运行。")
    sys.exit(1)


# ==================== 默认值，可用命令行覆盖 ====================
CFG_DEFAULT = r"configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml"
CKPT_DEFAULT = r"E:\rf\DEIM_2807636800\outputs\rf_deim_dfine_hgnetv2_n_mg_DySample_ca\best_stg2.pth"

SIZE = 640          # 输入边长，和训练/评测一致
WARMUP = 50         # 预热次数，丢弃不计
RUNS = 300          # 正式计时次数
OUT = "result_fps.txt"
# ===============================================================

LOG = []


def say(t=""):
    print(t)
    LOG.append(t)


def load_model(cfg_path, ckpt_path):
    """和 fig10.py 用同一套加载方式。"""
    from engine.core import YAMLConfig
    cfg = YAMLConfig(cfg_path, resume=ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck.get("ema", {}).get("module") or ck.get("model") or ck
    cfg.model.load_state_dict(sd, strict=False)
    m = cfg.model
    deployed = hasattr(m, "deploy")
    return (m.deploy() if deployed else m).eval(), deployed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="model", help="写进结果里的模型名")
    ap.add_argument("--config", default=CFG_DEFAULT)
    ap.add_argument("--ckpt", default=CKPT_DEFAULT)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--fp16", action="store_true", help="半精度，默认 FP32")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--runs", type=int, default=RUNS)
    a = ap.parse_args()

    if a.device == "cuda" and not torch.cuda.is_available():
        say("找不到可用的 CUDA，改用 CPU。")
        a.device = "cpu"

    for p in (a.config, a.ckpt):
        if not os.path.exists(p):
            say(f"路径不存在：{p}")
            sys.exit(1)

    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True

    say("=" * 62)
    say(f"模型      {a.name}")
    say(f"配置      {a.config}")
    say(f"权重      {a.ckpt}")

    model, deployed = load_model(a.config, a.ckpt)
    model = model.to(dev)

    dtype = torch.float32
    if a.fp16:
        if not cuda:
            say("CPU 下不启用半精度，继续用 FP32。")
            a.fp16 = False
        else:
            model = model.half()
            dtype = torch.float16

    n_param = sum(p.numel() for p in model.parameters())

    say(f"硬件      {torch.cuda.get_device_name(0) if cuda else platform.processor() or 'CPU'}")
    say(f"PyTorch   {torch.__version__}")
    say(f"精度      {'FP16' if a.fp16 else 'FP32'}")
    say(f"输入      1 x 3 x {a.size} x {a.size}  (batch size 1)")
    say(f"参数量    {n_param / 1e6:.3f} M")
    say(f"deploy()  {'已调用' if deployed else '该模型无此方法'}")
    say("-" * 62)

    x = torch.randn(1, 3, a.size, a.size, device=dev, dtype=dtype)

    # 预热：前若干次受 CUDA 初始化和 cuDNN 自动调优影响，必须丢掉
    with torch.no_grad():
        for _ in range(a.warmup):
            model(x)
    if cuda:
        torch.cuda.synchronize()

    # 正式计时：每次前后都同步，否则量到的是异步下发而不是真实计算
    ts = []
    with torch.no_grad():
        for _ in range(a.runs):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)

    ts.sort()
    mean = statistics.mean(ts)
    med = statistics.median(ts)
    sd = statistics.stdev(ts) if len(ts) > 1 else 0.0
    p95 = ts[int(len(ts) * 0.95) - 1]

    say(f"预热 {a.warmup} 次后计时 {a.runs} 次")
    say(f"  平均延迟   {mean:.2f} ms   (标准差 {sd:.2f})")
    say(f"  中位延迟   {med:.2f} ms")
    say(f"  P95 延迟   {p95:.2f} ms")
    say(f"  平均 FPS   {1000.0 / mean:.1f}")
    say(f"  中位 FPS   {1000.0 / med:.1f}")
    say("=" * 62)
    say()

    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"已追加写入 {OUT}")


if __name__ == "__main__":
    main()