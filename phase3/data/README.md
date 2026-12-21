# Data and split

The official TensorFlow Speech Commands mini archive contains 8,000 WAVs across eight command folders. The archive URL and registered checksum are in source_manifest.json and configs/audio.json. See the accompanying source README and the Warden paper. The parent Speech Commands dataset is available under CC BY 4.0 with attribution to Pete Warden and Google. TensorFlow distributes the tutorial subset.

The frozen split manifest has 7,973 retained paths. It combines the deduplicated Phase 2 manifest with the Phase 1 file fingerprints and the original low-energy flag. The registered input digests document the earlier files used to make it. Phase 1 assigned the partition using TensorFlow's filename-prefix hash. Phase 2 kept the alphabetically first path per exact PCM group. Phase 3 preserves the assigned partition. The low-energy flag means Phase 1 measured RMS below -45 dBFS.

Identify clips by relative WAV path. Speaker/session IDs are pseudonymous grouping keys. The project keeps all recordings from one ID in one partition. WAV files are retrieved from the authoritative archive or reused from a checked-out project. The training and evaluation programs verify each WAV read against the saved fingerprint.
