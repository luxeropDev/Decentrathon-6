"""PCIe probe for activation offloading on the T4: pinned D2H / H2D bandwidth, alone and while
the GPU runs fp16 GEMMs of a decoder layer's size, and how much the copies slow those GEMMs.

    python tools/probe_offload.py

One 57 MB block is the activations one decoder layer keeps for backward at the average batch
(826 real tokens x ~69.6 KB); 99 MB at the largest one (1,427 tokens).
"""

import time

import torch


def bandwidth(src, dst, stream, reps=10):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.cuda.stream(stream):
        for _ in range(reps):
            dst.copy_(src, non_blocking=True)
    stream.synchronize()
    return reps * src.numel() * src.element_size() / (time.perf_counter() - start) / 1e9


def gemms(a, w, reps):
    for _ in range(reps):
        torch.mm(a, w)


def main():
    dev = torch.device("cuda", 0)
    print(torch.cuda.get_device_name(0), torch.__version__)
    side = torch.cuda.Stream()
    for mb in (57, 99):
        n = mb * 2**20 // 2
        gpu = torch.empty(n, dtype=torch.float16, device=dev)
        host = torch.empty(n, dtype=torch.float16, pin_memory=True)
        bandwidth(gpu, host, side, 2)
        d2h = bandwidth(gpu, host, side)
        h2d = bandwidth(host, gpu, side)
        print(f"{mb} MB block: D2H {d2h:.2f} GB/s, H2D {h2d:.2f} GB/s (pinned, side stream)")

    # GEMMs of one layer's MLP at 826 tokens, with and without copies on the side stream
    a = torch.randn(826, 1536, dtype=torch.float16, device=dev)
    w = torch.randn(1536, 8960, dtype=torch.float16, device=dev)
    gemms(a, w, 20)
    torch.cuda.synchronize()
    start = time.perf_counter()
    gemms(a, w, 200)
    torch.cuda.synchronize()
    alone = time.perf_counter() - start
    n = 57 * 2**20 // 2
    gpu = torch.empty(n, dtype=torch.float16, device=dev)
    host = torch.empty(n, dtype=torch.float16, pin_memory=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.cuda.stream(side):
        for _ in range(20):
            host.copy_(gpu, non_blocking=True)
    gemms(a, w, 200)
    torch.cuda.synchronize()
    both = time.perf_counter() - start
    print(f"200 GEMMs 826x1536x8960: {alone * 1e3:.1f} ms alone, {both * 1e3:.1f} ms with "
          f"20 x 57 MB D2H on a side stream ({20 * 57 / 1e3 / both:.2f} GB/s achieved)")


if __name__ == "__main__":
    main()
