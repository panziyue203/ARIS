"""Benchmark params / MACs / latency for all model variants -> efficiency.json."""
import json
import sys

import torch

sys.path.insert(0, "src")
from models import GTFNet, count_flops

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/efficiency.json"
ORDER = ["frame_cnn", "mean_pool", "cnn_lstm", "cnn_tcn", "geo_tcn",
         "app_attn", "gtfnet"]
T = 30


def main():
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    eff = {}
    for name in ORDER:
        model = GTFNet(name, T=T).to(device).eval()
        counts = count_flops(model, T=T, img=128, geo=3)
        f = torch.zeros(1, T, 3, 128, 128, device=device)
        g = torch.zeros(1, T, 3, device=device)
        with torch.no_grad():
            for _ in range(20):
                model(f, g)
            torch.cuda.synchronize()
            import time
            t0 = time.time()
            for _ in range(50):
                model(f, g)
            torch.cuda.synchronize()
            ms = (time.time() - t0) / 50 * 1000
        eff[name] = {
            "params": counts["params"],
            "macs": counts["macs"],
            "window_ms": ms,
            "fps": (1000.0 / ms) * T,
        }
        print(name, eff[name], flush=True)
    with open(OUT, "w") as fp:
        json.dump(eff, fp, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
