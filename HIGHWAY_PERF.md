# HIGHWAY performance comparison

## Test specifics

- Generated at: `2026-04-14 01:34:49Z`
- Machine: `arm64` on `Darwin`
- Python: `3.13.9`
- Baseline NumPy: `2.5.0.dev0+git20260411.a475fcf` from `/tmp/numpy-baseline-c-site/numpy/__init__.py`
- Current NumPy: `2.5.0.dev0+git20260413.e954301` from `/Users/chris/ws/numpy/numpy/__init__.py`
- Baseline site-packages override: `/tmp/numpy-baseline-c-site`
- Warmup calls per case: `3`
- Timed repeats per case: `7`
- Each case's logical element count was calibrated on the baseline implementation to target about `10.0 ms` per call
- Calibration is capped to about `512 MiB` working set for reductions and `1024 MiB` for binary ops
- Calibration started from binary `N=2000000` and reduce `N=4000000`
- Calibration timing used `1` warmup call and `3` median samples on the baseline implementation
- Measurement order was randomized with seed `20266028`
- Each row was measured as a baseline/current pair in a serial run
- Masked cases use `where=` with approximately `50%` true entries
- Masked reductions use explicit `initial` values: dtype minimum for `maximum.reduce`, dtype maximum for `minimum.reduce`, and `-inf`/`inf` for floating-point reductions
- `direction=forward` means positive stride; `direction=reverse` means negative stride
- `contiguous=yes` means unit stride (`step` is `1` or `-1`); `contiguous=no` means stride magnitude `2` (`step` is `2` or `-2`)
- `speedup` is `old_ms / new_ms`; values below `1.0x` are regressions

## Extra columns

- `kind` distinguishes elementwise binary ufunc timings from reduction timings
- `actual dtype` makes aliasing visible for `intp`, `uintp`, and `longdouble`
- `current path` classifies the current implementation's dispatch for this benchmark row
- `step` makes the precise stride/sign of the benchmark explicit
- `logical elems` keeps the comparable working-set size visible
- `mask true %` matters because masked performance depends strongly on mask density

## Results


## Regression Summary

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | uint8 | uint8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 536870912 | 100.0% | 5.621 | 6.146 | **0.914x** |
| reduce | minimum | uint16 | uint16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 268435456 | 100.0% | 5.799 | 6.151 | **0.943x** |
| reduce | minimum | uint16 | uint16 | Highway contig | forward | yes | no | 1 | 268435456 | 100.0% | 5.713 | 6.055 | **0.943x** |
| reduce | maximum | int32 | int32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 134217728 | 100.0% | 5.804 | 6.146 | **0.944x** |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar runs | forward | yes | yes | 1 | 2762752 | 50.0% | 9.942 | 10.485 | **0.948x** |
| binary | minimum | int8 | int8 | Highway contig | forward | yes | no | 1 | 357913941 | 100.0% | 8.525 | 8.987 | **0.949x** |

## Speedup Summary

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 47126528 | 100.0% | 9.557 | 0.982 | 9.731x |
| reduce | maximum | int8 | int8 | Highway strided | reverse | no | no | -2 | 45785088 | 100.0% | 9.146 | 0.975 | 9.385x |
| reduce | minimum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 49259520 | 100.0% | 9.881 | 1.070 | 9.239x |
| reduce | maximum | int8 | int8 | Highway strided | forward | no | no | 2 | 44760064 | 100.0% | 8.852 | 0.965 | 9.178x |
| reduce | minimum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 46272512 | 100.0% | 9.212 | 1.007 | 9.148x |
| reduce | maximum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 47272960 | 100.0% | 9.565 | 1.129 | 8.475x |
| reduce | minimum | int8 | int8 | Highway strided | forward | no | no | 2 | 51288064 | 100.0% | 8.832 | 1.115 | 7.919x |
| reduce | minimum | int8 | int8 | Highway strided | reverse | no | no | -2 | 56411136 | 100.0% | 9.842 | 1.261 | 7.805x |
| reduce | minimum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 46039040 | 100.0% | 9.763 | 2.043 | 4.779x |
| reduce | maximum | int16 | int16 | Highway strided | forward | no | no | 2 | 46777344 | 100.0% | 9.406 | 2.026 | 4.643x |
| reduce | minimum | int16 | int16 | Highway strided | forward | no | no | 2 | 50598912 | 100.0% | 10.103 | 2.185 | 4.623x |
| reduce | minimum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 50991104 | 100.0% | 10.211 | 2.211 | 4.619x |
| reduce | minimum | int16 | int16 | Highway strided | reverse | no | no | -2 | 43853824 | 100.0% | 8.698 | 1.892 | 4.598x |
| reduce | maximum | int16 | int16 | Highway strided | reverse | no | no | -2 | 50449408 | 100.0% | 10.465 | 2.444 | 4.281x |
| binary | minimum | int8 | int8 | Highway strided | forward | no | no | 2 | 42530816 | 100.0% | 10.454 | 2.448 | 4.271x |
| binary | minimum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 41127936 | 100.0% | 9.972 | 2.431 | 4.102x |
| binary | maximum | int8 | int8 | Highway strided | forward | no | no | 2 | 42942464 | 100.0% | 10.456 | 2.604 | 4.015x |
| reduce | maximum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 46530560 | 100.0% | 8.366 | 2.096 | 3.992x |
| reduce | maximum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 50558976 | 100.0% | 8.677 | 2.254 | 3.850x |
| binary | minimum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 40428544 | 100.0% | 9.946 | 2.603 | 3.821x |
| binary | minimum | int8 | int8 | Highway strided | reverse | no | no | -2 | 36199424 | 100.0% | 8.745 | 2.318 | 3.772x |
| binary | maximum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 53596160 | 100.0% | 10.717 | 3.116 | 3.439x |
| binary | maximum | int8 | int8 | Highway strided | reverse | no | no | -2 | 38278144 | 100.0% | 9.259 | 2.707 | 3.421x |
| binary | maximum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 47976448 | 100.0% | 10.167 | 3.109 | 3.270x |
| reduce | minimum | uint32 | uint32 | Highway strided | reverse | no | no | -2 | 44418048 | 100.0% | 10.338 | 3.888 | 2.659x |
| reduce | minimum | int32 | int32 | Highway strided | reverse | no | no | -2 | 40302592 | 100.0% | 9.327 | 3.556 | 2.623x |
| reduce | minimum | int32 | int32 | Highway strided | forward | no | no | 2 | 38278144 | 100.0% | 8.826 | 3.402 | 2.594x |
| reduce | minimum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 44539904 | 100.0% | 10.149 | 3.999 | 2.538x |
| reduce | maximum | int32 | int32 | Highway strided | forward | no | no | 2 | 44101632 | 100.0% | 9.042 | 3.915 | 2.310x |
| reduce | maximum | int32 | int32 | Highway strided | reverse | no | no | -2 | 49972224 | 100.0% | 10.080 | 4.382 | 2.300x |
| reduce | maximum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 50120704 | 100.0% | 10.485 | 4.622 | 2.268x |
| reduce | maximum | uint32 | uint32 | Highway strided | reverse | no | no | -2 | 50338816 | 100.0% | 10.340 | 4.841 | 2.136x |
| binary | maximum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 38327296 | 100.0% | 9.679 | 4.576 | 2.115x |
| binary | minimum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 42039296 | 100.0% | 10.407 | 4.996 | 2.083x |
| binary | maximum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 41166848 | 100.0% | 10.300 | 5.150 | 2.000x |
| binary | minimum | int16 | int16 | Highway strided | reverse | no | no | -2 | 37135360 | 100.0% | 9.203 | 4.737 | 1.943x |
| binary | minimum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 38083584 | 100.0% | 9.393 | 4.884 | 1.923x |
| binary | minimum | int16 | int16 | Highway strided | forward | no | no | 2 | 41198592 | 100.0% | 10.340 | 5.640 | 1.833x |
| binary | maximum | int16 | int16 | Highway strided | forward | no | no | 2 | 49989632 | 100.0% | 10.877 | 6.131 | 1.774x |
| binary | maximum | int16 | int16 | Highway strided | reverse | no | no | -2 | 50178048 | 100.0% | 11.039 | 6.554 | 1.684x |
| binary | maximum | int32 | int32 | Highway strided | forward | no | no | 2 | 36720640 | 100.0% | 11.135 | 8.984 | 1.239x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2119680 | 50.0% | 10.011 | 8.382 | 1.194x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2141184 | 50.1% | 10.165 | 8.628 | 1.178x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2188288 | 50.0% | 10.503 | 8.942 | 1.175x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2184192 | 50.0% | 10.253 | 8.738 | 1.173x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2158592 | 50.1% | 9.973 | 8.503 | 1.173x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2170880 | 49.9% | 10.268 | 8.787 | 1.169x |
| reduce | maximum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2421760 | 50.0% | 10.230 | 8.792 | 1.164x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2234368 | 50.0% | 10.422 | 8.994 | 1.159x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2224128 | 50.0% | 10.300 | 8.919 | 1.155x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2113536 | 50.0% | 9.803 | 8.512 | 1.152x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2191360 | 50.0% | 10.120 | 8.877 | 1.140x |
| reduce | maximum | int64 | int64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2451456 | 50.0% | 10.123 | 8.898 | 1.138x |
| reduce | minimum | uint64 | uint64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 1255424 | 50.0% | 5.147 | 4.537 | 1.134x |
| reduce | maximum | uint64 | uint64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2509824 | 50.0% | 10.183 | 8.994 | 1.132x |
| binary | minimum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2363392 | 50.0% | 9.941 | 8.794 | 1.130x |
| reduce | maximum | uint64 | uint64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2482176 | 50.0% | 10.009 | 8.919 | 1.122x |
| reduce | minimum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2499584 | 50.0% | 10.014 | 8.930 | 1.121x |
| reduce | maximum | int64 | int64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2379776 | 50.0% | 9.686 | 8.637 | 1.121x |
| reduce | minimum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2496512 | 50.0% | 10.350 | 9.246 | 1.119x |
| binary | minimum | uint16 | uint16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2347008 | 50.0% | 9.928 | 8.877 | 1.118x |
| binary | minimum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2368512 | 50.0% | 9.782 | 8.747 | 1.118x |
| binary | minimum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2281472 | 50.0% | 9.518 | 8.511 | 1.118x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2221056 | 50.0% | 10.126 | 9.061 | 1.118x |
| binary | maximum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2447360 | 50.0% | 10.307 | 9.223 | 1.118x |
| binary | maximum | int8 | int8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2072576 | 50.0% | 8.760 | 7.841 | 1.117x |
| reduce | minimum | int64 | int64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2415616 | 50.0% | 9.604 | 8.598 | 1.117x |
| reduce | maximum | uint32 | uint32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2372608 | 50.0% | 9.738 | 8.742 | 1.114x |
| reduce | minimum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2500608 | 50.0% | 9.934 | 8.944 | 1.111x |
| binary | maximum | uint32 | uint32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2397184 | 50.0% | 9.877 | 8.895 | 1.110x |
| reduce | minimum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2428928 | 50.0% | 9.766 | 8.809 | 1.109x |
| reduce | minimum | uint64 | uint64 | Highway strided | reverse | no | no | -2 | 33554432 | 100.0% | 6.717 | 6.068 | 1.107x |
| reduce | maximum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2406400 | 50.0% | 9.665 | 8.751 | 1.104x |
| binary | maximum | int8 | int8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2308096 | 50.0% | 9.462 | 8.572 | 1.104x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2157568 | 50.0% | 9.721 | 8.809 | 1.104x |
| binary | minimum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2252800 | 50.0% | 9.382 | 8.515 | 1.102x |
| binary | maximum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 36934656 | 100.0% | 9.811 | 8.911 | 1.101x |
| binary | minimum | int16 | int16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2257920 | 50.0% | 9.354 | 8.500 | 1.100x |
| binary | maximum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2273280 | 50.0% | 9.499 | 8.635 | 1.100x |

## Results

### Rows 1-10

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | float32 | float32 | Highway contig | forward | yes | no | 1 | 89478485 | 100.0% | 8.522 | 8.766 | 0.972x |
| binary | maximum | float32 | float32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2493440 | 50.0% | 10.005 | 9.585 | 1.044x |
| binary | maximum | float32 | float32 | scalar fallback | forward | no | no | 2 | 28317696 | 100.0% | 9.082 | 9.157 | 0.992x |
| binary | maximum | float32 | float32 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2432000 | 50.0% | 9.860 | 10.015 | 0.985x |
| binary | maximum | float32 | float32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 86862848 | 100.0% | 8.301 | 8.083 | 1.027x |
| binary | maximum | float32 | float32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2435072 | 50.0% | 9.699 | 9.328 | 1.040x |
| binary | maximum | float32 | float32 | scalar fallback | reverse | no | no | -2 | 32191488 | 100.0% | 11.312 | 10.767 | 1.051x |
| binary | maximum | float32 | float32 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2417664 | 50.0% | 10.061 | 10.049 | 1.001x |
| binary | maximum | float64 | float64 | Highway contig | forward | yes | no | 1 | 44739242 | 100.0% | 8.485 | 8.311 | 1.021x |
| binary | maximum | float64 | float64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2463744 | 50.0% | 9.678 | 9.588 | 1.009x |

### Rows 11-20

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | float64 | float64 | scalar fallback | forward | no | no | 2 | 21761024 | 100.0% | 9.259 | 9.289 | 0.997x |
| binary | maximum | float64 | float64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2425856 | 50.0% | 9.905 | 10.010 | 0.990x |
| binary | maximum | float64 | float64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 44739242 | 100.0% | 8.477 | 8.532 | 0.994x |
| binary | maximum | float64 | float64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2393088 | 50.0% | 9.475 | 9.408 | 1.007x |
| binary | maximum | float64 | float64 | scalar fallback | reverse | no | no | -2 | 20612096 | 100.0% | 9.371 | 8.816 | 1.063x |
| binary | maximum | float64 | float64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2327552 | 50.0% | 9.661 | 9.698 | 0.996x |
| binary | maximum | int16 | int16 | Highway contig | forward | yes | no | 1 | 178956970 | 100.0% | 8.883 | 8.610 | 1.032x |
| binary | maximum | int16 | int16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2656256 | 50.0% | 9.760 | 9.594 | 1.017x |
| binary | maximum | int16 | int16 | Highway strided | forward | no | no | 2 | 49989632 | 100.0% | 10.877 | 6.131 | 1.774x |
| binary | maximum | int16 | int16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2405376 | 50.0% | 9.934 | 9.140 | 1.087x |

### Rows 21-30

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | int16 | int16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 178956970 | 100.0% | 8.931 | 8.549 | 1.045x |
| binary | maximum | int16 | int16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2716672 | 50.0% | 10.076 | 9.917 | 1.016x |
| binary | maximum | int16 | int16 | Highway strided | reverse | no | no | -2 | 50178048 | 100.0% | 11.039 | 6.554 | 1.684x |
| binary | maximum | int16 | int16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2387968 | 49.9% | 9.899 | 9.082 | 1.090x |
| binary | maximum | int32 | int32 | Highway contig | forward | yes | no | 1 | 89478485 | 100.0% | 8.590 | 8.867 | 0.969x |
| binary | maximum | int32 | int32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2585600 | 50.0% | 9.497 | 9.325 | 1.018x |
| binary | maximum | int32 | int32 | Highway strided | forward | no | no | 2 | 36720640 | 100.0% | 11.135 | 8.984 | 1.239x |
| binary | maximum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2414592 | 50.0% | 10.209 | 9.476 | 1.077x |
| binary | maximum | int32 | int32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 86424576 | 100.0% | 8.248 | 8.070 | 1.022x |
| binary | maximum | int32 | int32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2640896 | 50.0% | 9.779 | 9.636 | 1.015x |

### Rows 31-40

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | int32 | int32 | Highway strided | reverse | no | no | -2 | 39785472 | 100.0% | 10.637 | 10.190 | 1.044x |
| binary | maximum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2273280 | 50.0% | 9.499 | 8.635 | 1.100x |
| binary | maximum | int64 | int64 | Highway contig | forward | yes | no | 1 | 44739242 | 100.0% | 9.040 | 8.568 | 1.055x |
| binary | maximum | int64 | int64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2634752 | 50.0% | 9.587 | 9.327 | 1.028x |
| binary | maximum | int64 | int64 | scalar fallback | forward | no | no | 2 | 22369621 | 100.0% | 9.200 | 9.682 | 0.950x |
| binary | maximum | int64 | int64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2395136 | 50.0% | 9.859 | 9.463 | 1.042x |
| binary | maximum | int64 | int64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 44564480 | 100.0% | 8.571 | 8.451 | 1.014x |
| binary | maximum | int64 | int64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2727936 | 50.0% | 10.009 | 9.883 | 1.013x |
| binary | maximum | int64 | int64 | scalar fallback | reverse | no | no | -2 | 22369621 | 100.0% | 9.207 | 9.223 | 0.998x |
| binary | maximum | int64 | int64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2406400 | 50.0% | 10.309 | 9.544 | 1.080x |

### Rows 41-50

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | int8 | int8 | Highway contig | forward | yes | no | 1 | 357913941 | 100.0% | 8.759 | 8.617 | 1.016x |
| binary | maximum | int8 | int8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2673664 | 50.0% | 9.985 | 9.694 | 1.030x |
| binary | maximum | int8 | int8 | Highway strided | forward | no | no | 2 | 42942464 | 100.0% | 10.456 | 2.604 | 4.015x |
| binary | maximum | int8 | int8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2308096 | 50.0% | 9.462 | 8.572 | 1.104x |
| binary | maximum | int8 | int8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 356616192 | 100.0% | 8.741 | 8.394 | 1.041x |
| binary | maximum | int8 | int8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2724864 | 50.0% | 9.958 | 9.757 | 1.021x |
| binary | maximum | int8 | int8 | Highway strided | reverse | no | no | -2 | 38278144 | 100.0% | 9.259 | 2.707 | 3.421x |
| binary | maximum | int8 | int8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2072576 | 50.0% | 8.760 | 7.841 | 1.117x |
| binary | maximum | uint16 | uint16 | Highway contig | forward | yes | no | 1 | 150376448 | 100.0% | 7.188 | 7.251 | 0.991x |
| binary | maximum | uint16 | uint16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2530304 | 50.0% | 9.475 | 9.185 | 1.032x |

### Rows 51-60

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 38327296 | 100.0% | 9.679 | 4.576 | 2.115x |
| binary | maximum | uint16 | uint16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2347008 | 49.9% | 9.572 | 8.897 | 1.076x |
| binary | maximum | uint16 | uint16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 178956970 | 100.0% | 9.043 | 8.517 | 1.062x |
| binary | maximum | uint16 | uint16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2574336 | 50.0% | 9.531 | 9.380 | 1.016x |
| binary | maximum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 41166848 | 100.0% | 10.300 | 5.150 | 2.000x |
| binary | maximum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2340864 | 50.1% | 9.670 | 8.927 | 1.083x |
| binary | maximum | uint32 | uint32 | Highway contig | forward | yes | no | 1 | 89478485 | 100.0% | 8.592 | 8.520 | 1.008x |
| binary | maximum | uint32 | uint32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2745344 | 50.0% | 10.048 | 9.899 | 1.015x |
| binary | maximum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 36934656 | 100.0% | 9.811 | 8.911 | 1.101x |
| binary | maximum | uint32 | uint32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2397184 | 50.0% | 9.877 | 8.895 | 1.110x |

### Rows 61-70

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | uint32 | uint32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 89478485 | 100.0% | 8.723 | 8.701 | 1.003x |
| binary | maximum | uint32 | uint32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2761728 | 50.0% | 10.128 | 9.873 | 1.026x |
| binary | maximum | uint32 | uint32 | Highway strided | reverse | no | no | -2 | 19950592 | 100.0% | 5.234 | 5.174 | 1.012x |
| binary | maximum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2447360 | 50.0% | 10.307 | 9.223 | 1.118x |
| binary | maximum | uint64 | uint64 | Highway contig | forward | yes | no | 1 | 44739242 | 100.0% | 8.725 | 8.618 | 1.012x |
| binary | maximum | uint64 | uint64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2637824 | 50.0% | 9.647 | 9.443 | 1.022x |
| binary | maximum | uint64 | uint64 | scalar fallback | forward | no | no | 2 | 22369621 | 100.0% | 9.080 | 9.019 | 1.007x |
| binary | maximum | uint64 | uint64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2348032 | 50.0% | 9.826 | 9.181 | 1.070x |
| binary | maximum | uint64 | uint64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 44739242 | 100.0% | 8.635 | 8.507 | 1.015x |
| binary | maximum | uint64 | uint64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2719744 | 50.0% | 9.873 | 9.698 | 1.018x |

### Rows 71-80

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | maximum | uint64 | uint64 | scalar fallback | reverse | no | no | -2 | 22369621 | 100.0% | 9.044 | 8.917 | 1.014x |
| binary | maximum | uint64 | uint64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2396160 | 50.0% | 10.154 | 9.300 | 1.092x |
| binary | maximum | uint8 | uint8 | Highway contig | forward | yes | no | 1 | 357913941 | 100.0% | 8.610 | 8.557 | 1.006x |
| binary | maximum | uint8 | uint8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2542592 | 50.0% | 9.467 | 9.254 | 1.023x |
| binary | maximum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 53596160 | 100.0% | 10.717 | 3.116 | 3.439x |
| binary | maximum | uint8 | uint8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2256896 | 50.0% | 9.243 | 8.547 | 1.081x |
| binary | maximum | uint8 | uint8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 357913941 | 100.0% | 8.434 | 8.483 | 0.994x |
| binary | maximum | uint8 | uint8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2674688 | 50.0% | 10.021 | 9.613 | 1.042x |
| binary | maximum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 47976448 | 100.0% | 10.167 | 3.109 | 3.270x |
| binary | maximum | uint8 | uint8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2369536 | 50.0% | 9.800 | 8.956 | 1.094x |

### Rows 81-90

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | float32 | float32 | Highway contig | forward | yes | no | 1 | 89478485 | 100.0% | 8.620 | 8.472 | 1.018x |
| binary | minimum | float32 | float32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2459648 | 50.0% | 9.931 | 9.460 | 1.050x |
| binary | minimum | float32 | float32 | scalar fallback | forward | no | no | 2 | 32273408 | 100.0% | 10.639 | 11.135 | 0.955x |
| binary | minimum | float32 | float32 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2441216 | 50.0% | 10.006 | 10.021 | 0.999x |
| binary | minimum | float32 | float32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 89478485 | 100.0% | 8.732 | 8.674 | 1.007x |
| binary | minimum | float32 | float32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2421760 | 50.0% | 9.696 | 9.277 | 1.045x |
| binary | minimum | float32 | float32 | scalar fallback | reverse | no | no | -2 | 29471744 | 100.0% | 9.635 | 9.551 | 1.009x |
| binary | minimum | float32 | float32 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2426880 | 50.0% | 9.907 | 10.071 | 0.984x |
| binary | minimum | float64 | float64 | Highway contig | forward | yes | no | 1 | 44739242 | 100.0% | 8.747 | 8.498 | 1.029x |
| binary | minimum | float64 | float64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2359296 | 50.0% | 9.417 | 9.621 | 0.979x |

### Rows 91-100

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | float64 | float64 | scalar fallback | forward | no | no | 2 | 22369621 | 100.0% | 9.490 | 9.723 | 0.976x |
| binary | minimum | float64 | float64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2439168 | 50.0% | 10.177 | 10.236 | 0.994x |
| binary | minimum | float64 | float64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 44739242 | 100.0% | 8.657 | 8.634 | 1.003x |
| binary | minimum | float64 | float64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2427904 | 50.0% | 9.602 | 9.593 | 1.001x |
| binary | minimum | float64 | float64 | scalar fallback | reverse | no | no | -2 | 22369621 | 100.0% | 9.454 | 9.685 | 0.976x |
| binary | minimum | float64 | float64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2409472 | 50.0% | 10.027 | 10.060 | 0.997x |
| binary | minimum | int16 | int16 | Highway contig | forward | yes | no | 1 | 178956970 | 100.0% | 8.855 | 9.305 | 0.952x |
| binary | minimum | int16 | int16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2641920 | 50.0% | 10.530 | 9.666 | 1.089x |
| binary | minimum | int16 | int16 | Highway strided | forward | no | no | 2 | 41198592 | 100.0% | 10.340 | 5.640 | 1.833x |
| binary | minimum | int16 | int16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2257920 | 50.0% | 9.354 | 8.500 | 1.100x |

### Rows 101-110

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | int16 | int16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 178956970 | 100.0% | 8.636 | 8.420 | 1.026x |
| binary | minimum | int16 | int16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2607104 | 50.0% | 9.685 | 9.462 | 1.024x |
| binary | minimum | int16 | int16 | Highway strided | reverse | no | no | -2 | 37135360 | 100.0% | 9.203 | 4.737 | 1.943x |
| binary | minimum | int16 | int16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2269184 | 50.1% | 9.474 | 8.682 | 1.091x |
| binary | minimum | int32 | int32 | Highway contig | forward | yes | no | 1 | 89478485 | 100.0% | 8.648 | 8.503 | 1.017x |
| binary | minimum | int32 | int32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2637824 | 50.0% | 9.662 | 9.524 | 1.014x |
| binary | minimum | int32 | int32 | Highway strided | forward | no | no | 2 | 40462336 | 100.0% | 10.579 | 10.265 | 1.031x |
| binary | minimum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2368512 | 50.0% | 9.782 | 8.747 | 1.118x |
| binary | minimum | int32 | int32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 89478485 | 100.0% | 8.600 | 8.879 | 0.969x |
| binary | minimum | int32 | int32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2569216 | 50.0% | 9.391 | 9.279 | 1.012x |

### Rows 111-120

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | int32 | int32 | Highway strided | reverse | no | no | -2 | 39808000 | 100.0% | 10.352 | 9.963 | 1.039x |
| binary | minimum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2363392 | 50.0% | 9.941 | 8.794 | 1.130x |
| binary | minimum | int64 | int64 | Highway contig | forward | yes | no | 1 | 43216896 | 100.0% | 8.864 | 8.174 | 1.084x |
| binary | minimum | int64 | int64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2660352 | 50.0% | 9.679 | 9.493 | 1.020x |
| binary | minimum | int64 | int64 | scalar fallback | forward | no | no | 2 | 22141952 | 100.0% | 9.032 | 9.364 | 0.965x |
| binary | minimum | int64 | int64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2215936 | 50.0% | 9.381 | 8.806 | 1.065x |
| binary | minimum | int64 | int64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 44739242 | 100.0% | 8.884 | 8.594 | 1.034x |
| binary | minimum | int64 | int64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2598912 | 50.0% | 9.428 | 9.201 | 1.025x |
| binary | minimum | int64 | int64 | scalar fallback | reverse | no | no | -2 | 22369621 | 100.0% | 9.780 | 9.648 | 1.014x |
| binary | minimum | int64 | int64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2290688 | 50.0% | 9.406 | 8.835 | 1.065x |

### Rows 121-130

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | int8 | int8 | Highway contig | forward | yes | no | 1 | 357913941 | 100.0% | 8.525 | 8.987 | **0.949x** |
| binary | minimum | int8 | int8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2667520 | 50.0% | 9.829 | 9.425 | 1.043x |
| binary | minimum | int8 | int8 | Highway strided | forward | no | no | 2 | 42530816 | 100.0% | 10.454 | 2.448 | 4.271x |
| binary | minimum | int8 | int8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2387968 | 50.0% | 9.848 | 9.014 | 1.092x |
| binary | minimum | int8 | int8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 357913941 | 100.0% | 8.566 | 8.467 | 1.012x |
| binary | minimum | int8 | int8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2684928 | 50.0% | 10.631 | 9.698 | 1.096x |
| binary | minimum | int8 | int8 | Highway strided | reverse | no | no | -2 | 36199424 | 100.0% | 8.745 | 2.318 | 3.772x |
| binary | minimum | int8 | int8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2276352 | 50.0% | 9.317 | 8.706 | 1.070x |
| binary | minimum | uint16 | uint16 | Highway contig | forward | yes | no | 1 | 178956970 | 100.0% | 9.093 | 8.447 | 1.076x |
| binary | minimum | uint16 | uint16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2747392 | 50.0% | 10.097 | 9.894 | 1.020x |

### Rows 131-140

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 42039296 | 100.0% | 10.407 | 4.996 | 2.083x |
| binary | minimum | uint16 | uint16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2347008 | 50.0% | 9.928 | 8.877 | 1.118x |
| binary | minimum | uint16 | uint16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 178956970 | 100.0% | 8.732 | 8.572 | 1.019x |
| binary | minimum | uint16 | uint16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2716672 | 50.0% | 10.296 | 10.089 | 1.021x |
| binary | minimum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 38083584 | 100.0% | 9.393 | 4.884 | 1.923x |
| binary | minimum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2252800 | 50.0% | 9.382 | 8.515 | 1.102x |
| binary | minimum | uint32 | uint32 | Highway contig | forward | yes | no | 1 | 89478485 | 100.0% | 8.592 | 8.665 | 0.992x |
| binary | minimum | uint32 | uint32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2481152 | 50.0% | 9.435 | 9.337 | 1.010x |
| binary | minimum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 40394752 | 100.0% | 10.705 | 10.121 | 1.058x |
| binary | minimum | uint32 | uint32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2239488 | 50.0% | 9.089 | 8.377 | 1.085x |

### Rows 141-150

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | uint32 | uint32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 89478485 | 100.0% | 8.589 | 8.798 | 0.976x |
| binary | minimum | uint32 | uint32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2811904 | 50.0% | 10.636 | 10.179 | 1.045x |
| binary | minimum | uint32 | uint32 | Highway strided | reverse | no | no | -2 | 5039104 | 100.0% | 1.267 | 1.231 | 1.029x |
| binary | minimum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2281472 | 50.0% | 9.518 | 8.511 | 1.118x |
| binary | minimum | uint64 | uint64 | Highway contig | forward | yes | no | 1 | 44739242 | 100.0% | 8.858 | 8.514 | 1.040x |
| binary | minimum | uint64 | uint64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2711552 | 49.9% | 10.116 | 9.812 | 1.031x |
| binary | minimum | uint64 | uint64 | scalar fallback | forward | no | no | 2 | 22369621 | 100.0% | 8.906 | 9.037 | 0.985x |
| binary | minimum | uint64 | uint64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2365440 | 50.0% | 9.932 | 9.262 | 1.072x |
| binary | minimum | uint64 | uint64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 44739242 | 100.0% | 8.655 | 8.619 | 1.004x |
| binary | minimum | uint64 | uint64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2716672 | 50.0% | 9.983 | 9.805 | 1.018x |

### Rows 151-160

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | minimum | uint64 | uint64 | scalar fallback | reverse | no | no | -2 | 22369621 | 100.0% | 9.007 | 8.980 | 1.003x |
| binary | minimum | uint64 | uint64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2380800 | 49.9% | 9.940 | 9.311 | 1.068x |
| binary | minimum | uint8 | uint8 | Highway contig | forward | yes | no | 1 | 357913941 | 100.0% | 8.826 | 8.798 | 1.003x |
| binary | minimum | uint8 | uint8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2684928 | 50.0% | 9.822 | 9.524 | 1.031x |
| binary | minimum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 41127936 | 100.0% | 9.972 | 2.431 | 4.102x |
| binary | minimum | uint8 | uint8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2370560 | 50.0% | 9.757 | 8.946 | 1.091x |
| binary | minimum | uint8 | uint8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 357913941 | 100.0% | 8.887 | 8.521 | 1.043x |
| binary | minimum | uint8 | uint8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2779136 | 50.0% | 10.112 | 10.011 | 1.010x |
| binary | minimum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 40428544 | 100.0% | 9.946 | 2.603 | 3.821x |
| binary | minimum | uint8 | uint8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2354176 | 50.0% | 9.488 | 8.934 | 1.062x |

### Rows 161-170

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | float32 | float32 | Highway contig | forward | yes | no | 1 | 134217728 | 100.0% | 5.994 | 6.044 | 0.992x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar runs | forward | yes | yes | 1 | 2800640 | 50.0% | 10.151 | 10.525 | 0.964x |
| reduce | maximum | float32 | float32 | scalar fallback | forward | no | no | 2 | 67108864 | 100.0% | 7.266 | 7.219 | 1.007x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2224128 | 50.0% | 10.300 | 8.919 | 1.155x |
| reduce | maximum | float32 | float32 | scalar fallback | reverse | yes | no | -1 | 110931968 | 100.0% | 10.776 | 10.785 | 0.999x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2221056 | 50.0% | 10.126 | 9.061 | 1.118x |
| reduce | maximum | float32 | float32 | scalar fallback | reverse | no | no | -2 | 67108864 | 100.0% | 7.232 | 7.407 | 0.976x |
| reduce | maximum | float32 | float32 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2234368 | 50.0% | 10.422 | 8.994 | 1.159x |
| reduce | maximum | float64 | float64 | Highway contig | forward | yes | no | 1 | 67108864 | 100.0% | 6.194 | 6.463 | 0.958x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar runs | forward | yes | yes | 1 | 2757632 | 50.0% | 9.743 | 10.194 | 0.956x |

### Rows 171-180

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | float64 | float64 | scalar fallback | forward | no | no | 2 | 33554432 | 100.0% | 5.814 | 5.769 | 1.008x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2184192 | 50.0% | 10.253 | 8.738 | 1.173x |
| reduce | maximum | float64 | float64 | scalar fallback | reverse | yes | no | -1 | 67108864 | 100.0% | 7.276 | 7.221 | 1.008x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2113536 | 50.0% | 9.803 | 8.512 | 1.152x |
| reduce | maximum | float64 | float64 | scalar fallback | reverse | no | no | -2 | 33554432 | 100.0% | 5.840 | 5.700 | 1.025x |
| reduce | maximum | float64 | float64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2188288 | 50.0% | 10.503 | 8.942 | 1.175x |
| reduce | maximum | int16 | int16 | Highway contig | forward | yes | no | 1 | 268435456 | 100.0% | 5.850 | 5.856 | 0.999x |
| reduce | maximum | int16 | int16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2885632 | 50.0% | 10.041 | 9.855 | 1.019x |
| reduce | maximum | int16 | int16 | Highway strided | forward | no | no | 2 | 46777344 | 100.0% | 9.406 | 2.026 | 4.643x |
| reduce | maximum | int16 | int16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2429952 | 50.0% | 9.919 | 9.138 | 1.085x |

### Rows 181-190

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | int16 | int16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 268435456 | 100.0% | 5.785 | 5.762 | 1.004x |
| reduce | maximum | int16 | int16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2574336 | 49.9% | 9.806 | 9.105 | 1.077x |
| reduce | maximum | int16 | int16 | Highway strided | reverse | no | no | -2 | 50449408 | 100.0% | 10.465 | 2.444 | 4.281x |
| reduce | maximum | int16 | int16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2382848 | 50.0% | 9.576 | 8.726 | 1.097x |
| reduce | maximum | int32 | int32 | Highway contig | forward | yes | no | 1 | 134217728 | 100.0% | 6.173 | 6.237 | 0.990x |
| reduce | maximum | int32 | int32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2715648 | 50.0% | 9.528 | 9.145 | 1.042x |
| reduce | maximum | int32 | int32 | Highway strided | forward | no | no | 2 | 44101632 | 100.0% | 9.042 | 3.915 | 2.310x |
| reduce | maximum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2406400 | 50.0% | 9.665 | 8.751 | 1.104x |
| reduce | maximum | int32 | int32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 134217728 | 100.0% | 5.804 | 6.146 | **0.944x** |
| reduce | maximum | int32 | int32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2593792 | 50.0% | 9.810 | 9.155 | 1.072x |

### Rows 191-200

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | int32 | int32 | Highway strided | reverse | no | no | -2 | 49972224 | 100.0% | 10.080 | 4.382 | 2.300x |
| reduce | maximum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2473984 | 50.0% | 9.755 | 9.051 | 1.078x |
| reduce | maximum | int64 | int64 | Highway contig | forward | yes | no | 1 | 67108864 | 100.0% | 5.998 | 5.885 | 1.019x |
| reduce | maximum | int64 | int64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2791424 | 50.0% | 9.822 | 9.196 | 1.068x |
| reduce | maximum | int64 | int64 | Highway strided | forward | no | no | 2 | 33554432 | 100.0% | 6.212 | 6.277 | 0.990x |
| reduce | maximum | int64 | int64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2379776 | 50.0% | 9.686 | 8.637 | 1.121x |
| reduce | maximum | int64 | int64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 67108864 | 100.0% | 6.078 | 6.185 | 0.983x |
| reduce | maximum | int64 | int64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2712576 | 50.0% | 10.114 | 9.804 | 1.032x |
| reduce | maximum | int64 | int64 | Highway strided | reverse | no | no | -2 | 33554432 | 100.0% | 6.316 | 6.213 | 1.017x |
| reduce | maximum | int64 | int64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2451456 | 50.0% | 10.123 | 8.898 | 1.138x |

### Rows 201-210

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | int8 | int8 | Highway contig | forward | yes | no | 1 | 536870912 | 100.0% | 6.011 | 6.062 | 0.992x |
| reduce | maximum | int8 | int8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2746368 | 50.0% | 10.515 | 10.041 | 1.047x |
| reduce | maximum | int8 | int8 | Highway strided | forward | no | no | 2 | 44760064 | 100.0% | 8.852 | 0.965 | 9.178x |
| reduce | maximum | int8 | int8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2496512 | 50.0% | 10.077 | 9.660 | 1.043x |
| reduce | maximum | int8 | int8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 536870912 | 100.0% | 5.564 | 5.610 | 0.992x |
| reduce | maximum | int8 | int8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2631680 | 49.9% | 10.218 | 9.491 | 1.077x |
| reduce | maximum | int8 | int8 | Highway strided | reverse | no | no | -2 | 45785088 | 100.0% | 9.146 | 0.975 | 9.385x |
| reduce | maximum | int8 | int8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2432000 | 50.1% | 9.739 | 10.073 | 0.967x |
| reduce | maximum | uint16 | uint16 | Highway contig | forward | yes | no | 1 | 268435456 | 100.0% | 6.165 | 6.202 | 0.994x |
| reduce | maximum | uint16 | uint16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2795520 | 50.0% | 9.783 | 9.488 | 1.031x |

### Rows 211-220

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 46530560 | 100.0% | 8.366 | 2.096 | 3.992x |
| reduce | maximum | uint16 | uint16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2344960 | 50.0% | 9.351 | 9.088 | 1.029x |
| reduce | maximum | uint16 | uint16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 268435456 | 100.0% | 5.610 | 5.870 | 0.956x |
| reduce | maximum | uint16 | uint16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2434048 | 50.0% | 9.353 | 8.675 | 1.078x |
| reduce | maximum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 50558976 | 100.0% | 8.677 | 2.254 | 3.850x |
| reduce | maximum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2421760 | 50.0% | 10.230 | 8.792 | 1.164x |
| reduce | maximum | uint32 | uint32 | Highway contig | forward | yes | no | 1 | 134217728 | 100.0% | 6.012 | 5.847 | 1.028x |
| reduce | maximum | uint32 | uint32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2882560 | 50.0% | 9.911 | 9.627 | 1.030x |
| reduce | maximum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 50120704 | 100.0% | 10.485 | 4.622 | 2.268x |
| reduce | maximum | uint32 | uint32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2372608 | 50.0% | 9.738 | 8.742 | 1.114x |

### Rows 221-230

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | uint32 | uint32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 134217728 | 100.0% | 5.846 | 5.665 | 1.032x |
| reduce | maximum | uint32 | uint32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2673664 | 50.0% | 10.140 | 9.407 | 1.078x |
| reduce | maximum | uint32 | uint32 | Highway strided | reverse | no | no | -2 | 50338816 | 100.0% | 10.340 | 4.841 | 2.136x |
| reduce | maximum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2549760 | 50.0% | 10.171 | 9.766 | 1.041x |
| reduce | maximum | uint64 | uint64 | Highway contig | forward | yes | no | 1 | 67108864 | 100.0% | 6.145 | 6.239 | 0.985x |
| reduce | maximum | uint64 | uint64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2847744 | 50.0% | 9.520 | 9.406 | 1.012x |
| reduce | maximum | uint64 | uint64 | Highway strided | forward | no | no | 2 | 33554432 | 100.0% | 6.475 | 6.164 | 1.051x |
| reduce | maximum | uint64 | uint64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2482176 | 50.0% | 10.009 | 8.919 | 1.122x |
| reduce | maximum | uint64 | uint64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 67108864 | 100.0% | 5.864 | 5.974 | 0.982x |
| reduce | maximum | uint64 | uint64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2699264 | 50.0% | 9.902 | 9.440 | 1.049x |

### Rows 231-240

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | maximum | uint64 | uint64 | Highway strided | reverse | no | no | -2 | 33554432 | 100.0% | 6.315 | 6.031 | 1.047x |
| reduce | maximum | uint64 | uint64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2509824 | 50.0% | 10.183 | 8.994 | 1.132x |
| reduce | maximum | uint8 | uint8 | Highway contig | forward | yes | no | 1 | 536870912 | 100.0% | 5.823 | 5.825 | 1.000x |
| reduce | maximum | uint8 | uint8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2587648 | 50.0% | 9.236 | 8.795 | 1.050x |
| reduce | maximum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 47126528 | 100.0% | 9.557 | 0.982 | 9.731x |
| reduce | maximum | uint8 | uint8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2473984 | 50.0% | 10.398 | 9.827 | 1.058x |
| reduce | maximum | uint8 | uint8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 536870912 | 100.0% | 5.690 | 5.943 | 0.957x |
| reduce | maximum | uint8 | uint8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2627584 | 50.0% | 10.205 | 9.547 | 1.069x |
| reduce | maximum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 47272960 | 100.0% | 9.565 | 1.129 | 8.475x |
| reduce | maximum | uint8 | uint8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2361344 | 50.0% | 9.372 | 8.740 | 1.072x |

### Rows 241-250

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | float32 | float32 | Highway contig | forward | yes | no | 1 | 134217728 | 100.0% | 5.729 | 5.737 | 0.999x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar runs | forward | yes | yes | 1 | 2762752 | 50.0% | 9.942 | 10.485 | **0.948x** |
| reduce | minimum | float32 | float32 | scalar fallback | forward | no | no | 2 | 67108864 | 100.0% | 7.170 | 7.253 | 0.988x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2157568 | 50.0% | 9.721 | 8.809 | 1.104x |
| reduce | minimum | float32 | float32 | scalar fallback | reverse | yes | no | -1 | 105936896 | 100.0% | 10.123 | 9.943 | 1.018x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2119680 | 50.0% | 10.011 | 8.382 | 1.194x |
| reduce | minimum | float32 | float32 | scalar fallback | reverse | no | no | -2 | 67108864 | 100.0% | 7.132 | 7.232 | 0.986x |
| reduce | minimum | float32 | float32 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2191360 | 50.0% | 10.120 | 8.877 | 1.140x |
| reduce | minimum | float64 | float64 | Highway contig | forward | yes | no | 1 | 67108864 | 100.0% | 5.790 | 5.747 | 1.007x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar runs | forward | yes | yes | 1 | 2785280 | 50.0% | 9.894 | 10.410 | 0.951x |

### Rows 251-260

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | float64 | float64 | scalar fallback | forward | no | no | 2 | 33554432 | 100.0% | 5.568 | 5.707 | 0.976x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar fallback | forward | no | yes | 2 | 2141184 | 50.1% | 10.165 | 8.628 | 1.178x |
| reduce | minimum | float64 | float64 | scalar fallback | reverse | yes | no | -1 | 67108864 | 100.0% | 7.353 | 7.305 | 1.007x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar fallback | reverse | yes | yes | -1 | 2170880 | 49.9% | 10.268 | 8.787 | 1.169x |
| reduce | minimum | float64 | float64 | scalar fallback | reverse | no | no | -2 | 33554432 | 100.0% | 5.646 | 5.617 | 1.005x |
| reduce | minimum | float64 | float64 | masked wrapper -> scalar fallback | reverse | no | yes | -2 | 2158592 | 50.1% | 9.973 | 8.503 | 1.173x |
| reduce | minimum | int16 | int16 | Highway contig | forward | yes | no | 1 | 268435456 | 100.0% | 5.717 | 5.764 | 0.992x |
| reduce | minimum | int16 | int16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2752512 | 49.9% | 9.590 | 9.391 | 1.021x |
| reduce | minimum | int16 | int16 | Highway strided | forward | no | no | 2 | 50598912 | 100.0% | 10.103 | 2.185 | 4.623x |
| reduce | minimum | int16 | int16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2465792 | 50.0% | 10.056 | 9.441 | 1.065x |

### Rows 261-270

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | int16 | int16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 268435456 | 100.0% | 5.854 | 5.866 | 0.998x |
| reduce | minimum | int16 | int16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2637824 | 50.0% | 10.048 | 9.523 | 1.055x |
| reduce | minimum | int16 | int16 | Highway strided | reverse | no | no | -2 | 43853824 | 100.0% | 8.698 | 1.892 | 4.598x |
| reduce | minimum | int16 | int16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2461696 | 50.0% | 9.859 | 9.119 | 1.081x |
| reduce | minimum | int32 | int32 | Highway contig | forward | yes | no | 1 | 134217728 | 100.0% | 5.775 | 5.813 | 0.993x |
| reduce | minimum | int32 | int32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2769920 | 50.0% | 9.772 | 9.263 | 1.055x |
| reduce | minimum | int32 | int32 | Highway strided | forward | no | no | 2 | 38278144 | 100.0% | 8.826 | 3.402 | 2.594x |
| reduce | minimum | int32 | int32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2428928 | 50.0% | 9.766 | 8.809 | 1.109x |
| reduce | minimum | int32 | int32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 134217728 | 100.0% | 5.863 | 5.719 | 1.025x |
| reduce | minimum | int32 | int32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2613248 | 50.0% | 9.873 | 9.407 | 1.049x |

### Rows 271-280

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | int32 | int32 | Highway strided | reverse | no | no | -2 | 40302592 | 100.0% | 9.327 | 3.556 | 2.623x |
| reduce | minimum | int32 | int32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2500608 | 50.0% | 9.934 | 8.944 | 1.111x |
| reduce | minimum | int64 | int64 | Highway contig | forward | yes | no | 1 | 67108864 | 100.0% | 6.159 | 6.061 | 1.016x |
| reduce | minimum | int64 | int64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2800640 | 50.1% | 9.476 | 9.122 | 1.039x |
| reduce | minimum | int64 | int64 | Highway strided | forward | no | no | 2 | 33554432 | 100.0% | 6.176 | 6.277 | 0.984x |
| reduce | minimum | int64 | int64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2415616 | 50.0% | 9.604 | 8.598 | 1.117x |
| reduce | minimum | int64 | int64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 67108864 | 100.0% | 6.160 | 5.948 | 1.036x |
| reduce | minimum | int64 | int64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2710528 | 50.0% | 9.984 | 9.633 | 1.036x |
| reduce | minimum | int64 | int64 | Highway strided | reverse | no | no | -2 | 33554432 | 100.0% | 6.436 | 6.240 | 1.032x |
| reduce | minimum | int64 | int64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2378752 | 50.0% | 9.608 | 8.754 | 1.097x |

### Rows 281-290

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | int8 | int8 | Highway contig | forward | yes | no | 1 | 536870912 | 100.0% | 5.896 | 6.089 | 0.968x |
| reduce | minimum | int8 | int8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2752512 | 50.0% | 9.648 | 9.473 | 1.019x |
| reduce | minimum | int8 | int8 | Highway strided | forward | no | no | 2 | 51288064 | 100.0% | 8.832 | 1.115 | 7.919x |
| reduce | minimum | int8 | int8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2392064 | 50.0% | 9.980 | 9.119 | 1.094x |
| reduce | minimum | int8 | int8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 536870912 | 100.0% | 6.003 | 6.103 | 0.984x |
| reduce | minimum | int8 | int8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2583552 | 50.0% | 9.796 | 9.446 | 1.037x |
| reduce | minimum | int8 | int8 | Highway strided | reverse | no | no | -2 | 56411136 | 100.0% | 9.842 | 1.261 | 7.805x |
| reduce | minimum | int8 | int8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2368512 | 50.0% | 9.759 | 9.644 | 1.012x |
| reduce | minimum | uint16 | uint16 | Highway contig | forward | yes | no | 1 | 268435456 | 100.0% | 5.713 | 6.055 | **0.943x** |
| reduce | minimum | uint16 | uint16 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2744320 | 50.0% | 9.804 | 9.278 | 1.057x |

### Rows 291-300

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | uint16 | uint16 | Highway strided | forward | no | no | 2 | 50991104 | 100.0% | 10.211 | 2.211 | 4.619x |
| reduce | minimum | uint16 | uint16 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2449408 | 50.0% | 9.785 | 9.241 | 1.059x |
| reduce | minimum | uint16 | uint16 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 268435456 | 100.0% | 5.799 | 6.151 | **0.943x** |
| reduce | minimum | uint16 | uint16 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2469888 | 50.0% | 9.360 | 8.910 | 1.050x |
| reduce | minimum | uint16 | uint16 | Highway strided | reverse | no | no | -2 | 46039040 | 100.0% | 9.763 | 2.043 | 4.779x |
| reduce | minimum | uint16 | uint16 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2496512 | 50.0% | 10.350 | 9.246 | 1.119x |
| reduce | minimum | uint32 | uint32 | Highway contig | forward | yes | no | 1 | 134217728 | 100.0% | 6.043 | 5.846 | 1.034x |
| reduce | minimum | uint32 | uint32 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2728960 | 50.0% | 9.952 | 9.214 | 1.080x |
| reduce | minimum | uint32 | uint32 | Highway strided | forward | no | no | 2 | 44539904 | 100.0% | 10.149 | 3.999 | 2.538x |
| reduce | minimum | uint32 | uint32 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2510848 | 50.0% | 9.895 | 9.284 | 1.066x |

### Rows 301-310

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | uint32 | uint32 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 134217728 | 100.0% | 5.893 | 5.704 | 1.033x |
| reduce | minimum | uint32 | uint32 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2679808 | 50.0% | 10.294 | 9.451 | 1.089x |
| reduce | minimum | uint32 | uint32 | Highway strided | reverse | no | no | -2 | 44418048 | 100.0% | 10.338 | 3.888 | 2.659x |
| reduce | minimum | uint32 | uint32 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2499584 | 50.0% | 10.014 | 8.930 | 1.121x |
| reduce | minimum | uint64 | uint64 | Highway contig | forward | yes | no | 1 | 67108864 | 100.0% | 6.287 | 6.039 | 1.041x |
| reduce | minimum | uint64 | uint64 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2981888 | 50.0% | 10.361 | 9.925 | 1.044x |
| reduce | minimum | uint64 | uint64 | Highway strided | forward | no | no | 2 | 33554432 | 100.0% | 6.348 | 6.354 | 0.999x |
| reduce | minimum | uint64 | uint64 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2492416 | 50.0% | 9.856 | 9.015 | 1.093x |
| reduce | minimum | uint64 | uint64 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 67108864 | 100.0% | 6.158 | 5.989 | 1.028x |
| reduce | minimum | uint64 | uint64 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2694144 | 50.0% | 10.003 | 9.506 | 1.052x |

### Rows 311-320

| kind | op | dtype | actual dtype | current path | direction | contiguous | masked | step | logical elems | mask true % | old [ms] | new [ms] | speedup |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reduce | minimum | uint64 | uint64 | Highway strided | reverse | no | no | -2 | 33554432 | 100.0% | 6.717 | 6.068 | 1.107x |
| reduce | minimum | uint64 | uint64 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 1255424 | 50.0% | 5.147 | 4.537 | 1.134x |
| reduce | minimum | uint8 | uint8 | Highway contig | forward | yes | no | 1 | 536870912 | 100.0% | 5.911 | 5.862 | 1.008x |
| reduce | minimum | uint8 | uint8 | masked wrapper -> Highway contig | forward | yes | yes | 1 | 2596864 | 50.0% | 9.389 | 8.972 | 1.046x |
| reduce | minimum | uint8 | uint8 | Highway strided | forward | no | no | 2 | 49259520 | 100.0% | 9.881 | 1.070 | 9.239x |
| reduce | minimum | uint8 | uint8 | masked wrapper -> Highway strided | forward | no | yes | 2 | 2449408 | 50.0% | 9.983 | 9.280 | 1.076x |
| reduce | minimum | uint8 | uint8 | Highway contig (reverse rebase) | reverse | yes | no | -1 | 536870912 | 100.0% | 5.621 | 6.146 | **0.914x** |
| reduce | minimum | uint8 | uint8 | masked wrapper -> Highway contig (reverse rebase) | reverse | yes | yes | -1 | 2529280 | 50.0% | 9.815 | 9.273 | 1.058x |
| reduce | minimum | uint8 | uint8 | Highway strided | reverse | no | no | -2 | 46272512 | 100.0% | 9.212 | 1.007 | 9.148x |
| reduce | minimum | uint8 | uint8 | masked wrapper -> Highway strided | reverse | no | yes | -2 | 2362368 | 50.0% | 9.426 | 8.777 | 1.074x |
