# Speed and memory

Measured on the same 10 room photos (about 1024 px), models already downloaded, one run at a time, on an
Apple M4 with 16 GB. Runs vary by about ±10 %. The two MPS room-preset rows were measured on 2026-12-09 with
the size rule; the other rows are older, from before it (the rule adds 20 to 30 ms per photo).

| device | job | s / photo | 1000 photos | peak memory |
|---|---|---|---|---|
| MPS | room preset (SAM 3 + OneFormer + MoGe-2) | 6.8 | ~1.9 h | 9.4 GB |
| MPS, `--half` | room preset | 5.8 | ~1.6 h | 5.9 GB |
| MPS | 6 custom classes (SAM 3 + OneFormer) | 6.2 | ~1.7 h | 8.6 GB |
| MPS, `--half` | 6 custom classes | 4.5 | ~1.2 h | 4.9 GB |
| CPU only (3 photos) | room preset | 34 | ~10 h | 5.6 GB |

Peak memory is the process's peak footprint (unified memory: RAM and GPU together). SAM 3 takes most of the
time (one pass for the image, then a light pass per prompt), so time grows slowly with the number of prompts.
`--label-size full` on very large photos needs more memory.

## `--half`

`--half` runs SAM 3 and OneFormer in half precision (float16; MoGe-2 stays in full precision). What it did on
the photos above, against full precision:

- **Memory:** 3 to 3.7 GB less. The GPU's part of the peak went from 8.4 to 4.5 GB (room preset) and from
  8.0 to 3.3 GB (custom classes), so an 8 GB card should have room; we could only measure this on a Mac.
- **Room preset:** the same label on 99.9 % of the pixels, per-class IoU 0.998 or better (0.989 for *ignore*),
  the same 63 instances. 10 to 16 % faster across our runs.
- **Custom classes:** the same label on 98.9 % of the pixels and about 30 % faster. Nine photos changed by
  less than 1 %; on the tenth a detection close to the threshold went the other way and a tenth of that photo
  turned from *background* into *ignore*.

The labels are close but not identical, so `--half` is off by default. Turn it on when memory is tight.

## Not measured

**We have no CUDA numbers.** The code paths for NVIDIA GPUs, including `--half`, are the standard PyTorch
ones but were not run by us; neither was Windows. Reports and numbers are welcome.
