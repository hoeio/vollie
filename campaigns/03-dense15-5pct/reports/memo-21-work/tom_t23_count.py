#!/usr/bin/env python3
"""memo-21 T23, Tom: the draft layer's pass cost by count (one position per pass). Every output is *estimated*.
Per-weight costs are memo-19 T1's count of 0017's one-position Q4_0 kernel in the kit's Android build (the kernel the layer's
matrices would run on): A78 issue floor 7 cycles per 64 weights per position without the scalar FCVT/FMUL on the vector pipes,
9 with them (tom-host-tests.md section 1.2). Bus: 29.9 GB/s, the CPU-alone read rate of memo-21 bonnie-pricing.md section 3.1.
Clock 2,150 MHz, 4 threads. The pass cost lies between max(arithmetic, bus) (perfect overlap) and their sum (none).
Parts: fusing layer (2d -> d), attention (4 d^2), FFN (3 d ff), all Q4_0 (18 bytes per 32 weights); the layer's own K and V
history in fp16 at a 600-token context; the read-out through the rank-512 int8 sketch (vocab x 512 bytes, the 4096 x 512
fp16 projection) plus 256 exact Q6_K rows (210 bytes per 256 weights); the guess head the layer replaces is NOT subtracted.
usage: python3 -I -B tom_t23_count.py"""
SUBJ = {'Yi': (4096, 11008, 64000), 'Llama-2': (4096, 11008, 32000), 'DeepSeek': (4096, 11008, 102400)}
GHZ, THREADS, BUS = 2.15, 4, 29.9e9
CTX, RANK, EXACT = 600, 512, 256


def cost(d, ff, vocab, cyc64):
    w = 2 * d * d + 4 * d * d + 3 * d * ff
    q4 = w * 18 / 32
    ar = w / 64 * cyc64 / (GHZ * 1e9) / THREADS
    kv = CTX * 2 * d * 2
    ro = vocab * RANK + d * RANK * 2 + EXACT * d * 210 / 256
    bus = (q4 + kv + ro) / BUS
    ro_ar = vocab * RANK / 64 * 4 / (GHZ * 1e9) / THREADS        # int8 sketch dot, about 4 cycles per 64 int8 (estimated)
    return w, q4, ar + ro_ar, bus


def main():
    print('draft layer pass cost by count, one position, *estimated*')
    for name, (d, ff, v) in SUBJ.items():
        for c in (7, 9):
            w, q4, ar, bus = cost(d, ff, v, c)
            print(f'  {name:8s} A78 {c} cyc/64 w: weights {w / 1e6:.1f} M, Q4_0 {q4 / 1e6:.0f} MB; arithmetic {ar * 1e3:.2f} ms, '
                  f'bus {bus * 1e3:.2f} ms -> {max(ar, bus) * 1e3:.2f} to {(ar + bus) * 1e3:.2f} ms per pass')


def selftest():
    w, q4, _, _ = cost(4096, 11008, 32000, 7)
    assert w == 235_929_600 and abs(q4 / 1e6 - 132.7) < 0.1   # memo-21: 236 M weights, 133 MB at Q4_0


if __name__ == '__main__':
    selftest(); main()
