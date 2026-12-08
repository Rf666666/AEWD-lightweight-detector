"""
放到 DEIM 项目根目录，运行：python count_params.py
无需修改。结果会写入同目录下的 result.txt，把那个文件发给我即可。
"""

import os, sys, collections

try:
    import torch
except ImportError:
    print("请先激活环境：conda activate pytorch_2_8_0_py311")
    sys.exit(1)

OUT = []
def say(s=""):
    print(s)
    OUT.append(str(s))


def find_ckpt():
    best = None
    skip = {".git", "node_modules", "__pycache__", ".idea", ".vscode"}
    for dp, dn, fn in os.walk("."):
        dn[:] = [d for d in dn if d not in skip]
        for f in fn:
            if f.endswith((".pth", ".pt")):
                p = os.path.join(dp, f)
                try:
                    m = os.path.getmtime(p)
                except OSError:
                    continue
                if best is None or m > best[0]:
                    best = (m, p)
    return best[1] if best else None


def get_sd(obj):
    if not isinstance(obj, dict):
        return None
    for k in ("ema", "model", "state_dict"):
        if k in obj and isinstance(obj[k], dict):
            s = obj[k]
            if "module" in s and isinstance(s["module"], dict):
                s = s["module"]
            if any(hasattr(v, "numel") for v in s.values()):
                return s
    if any(hasattr(v, "numel") for v in obj.values()):
        return obj
    return None


def main():
    path = find_ckpt()
    if not path:
        say("没找到权重文件，请确认脚本放在 DEIM 根目录")
        return

    try:
        sd = get_sd(torch.load(path, map_location="cpu", weights_only=False))
    except Exception as e:
        say(f"读取失败：{e}")
        return
    if sd is None:
        say("文件中没有参数")
        return

    sd = {k: v for k, v in sd.items() if hasattr(v, "numel")}
    total = sum(v.numel() for v in sd.values())

    say(f"权重文件：{path}")
    say(f"总参数量：{total/1e6:.4f} M")
    say()

    # backbone 各 stage
    stages = collections.OrderedDict()
    for k, v in sd.items():
        if "backbone" not in k.lower():
            continue
        parts = k.split(".")
        name = None
        for i, p in enumerate(parts):
            pl = p.lower()
            if pl in ("stages", "stage", "blocks") and i + 1 < len(parts):
                name = f"{pl}[{parts[i+1]}]"
                break
            if pl.startswith("stage") and len(pl) > 5:
                name = p
                break
        if name is None:
            name = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
        stages[name] = stages.get(name, 0) + v.numel()

    say("backbone 各部分：")
    for k, n in stages.items():
        say(f"  {k:<16s} {n/1e6:>8.4f} M  ({n/total*100:.1f}%)")

    if stages:
        def idx(s):
            d = "".join(c for c in s if c.isdigit())
            return int(d) if d else -1
        ln = max(stages, key=idx)
        lv = stages[ln]
        say()
        say(f">>> 最后一级 {ln}：{lv/1e6:.4f} M")
        say(f">>> 移除后总参数量：{(total-lv)/1e6:.4f} M（降 {lv/total*100:.1f}%）")

    # 只在识别失败时才附参数名
    if not stages:
        say()
        say("未识别出 stage，backbone 参数名前 20 项：")
        for k in [x for x in sd if "backbone" in x.lower()][:20]:
            say(f"  {k}  {tuple(sd[k].shape)}")

    with open("result.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("\n结果已写入 result.txt，把这个文件发过去即可。")


if __name__ == "__main__":
    main()