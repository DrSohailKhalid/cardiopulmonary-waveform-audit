# Audio data

The audio is not part of this repository. Both corpora are public:

1. **HLS-CMDS, version 3**, Mendeley Data, https://doi.org/10.17632/8972jxbpmp.3 (CC BY 4.0): 535 WAV files (4 kHz, 16 bit, mono, 15 s) and three tables.
2. **Second corpus**, https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features- (commit c4b93f1): 1,000 WAV files of heart sounds (8 kHz, 16 bit, mono) in five audio archives, one per class. The repository states no license, so its files are identified here only by name and digest.

Place them as follows. Subfolders below the five class folders are allowed.

```
data/
├── raw/
│   ├── HS/      50 standalone heart sounds, F_AF_A.wav ...
│   ├── LS/      50 standalone lung sounds, F_CC_LLA.wav ...
│   ├── Mix1/    145 cardiac sources, H0001.wav to H0145.wav
│   ├── Mix2/    145 pulmonary sources, L0001.wav to L0145.wav
│   └── Mix3/    145 mixtures, M0001.wav to M0145.wav
├── meta/        HS.csv, LS.csv, Mix.csv
└── pcg/
    ├── N/  AS/  MR/  MS/  MVP/    200 files each, New_N_001.wav ...
```

Other locations can be given with the environment variables `HLS_RAW`, `HLS_META`, and `HLS_PCG`.

The scripts stop if a corpus does not hold the expected files in the expected format. `results/file_digests.csv` and `results/corpus2_files.csv` hold the SHA-256 digest of the decoded samples of every file, so that a downloaded copy can be compared with the one used here.
