# QOBLIB maximum independent set on IBM Kingston

**Archit Chadalawada and Dhinakaran Vinayagamurthy · IBM Quantum**

This companion replays 250 graph-trials on all 50 [QOBLIB independent-set instances](https://github.com/ZIB-AOPT/QOBLIB/tree/d50de5a4153261a0f1e0d184b38b11537f3c2fef/07-independentset) from saved numerical measurements. It requires **no IBM Quantum account or hardware access**. It includes the angles, seeds, histograms and solver, not a hardware submission client.

## Reproduce the results

Use a fresh Python environment. [REPRODUCE.txt](REPRODUCE.txt) describes the recorded versions, file schema, offline retraining and optional witness verification.

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements.txt
python -I fetch.py
python -I replay.py --instance farm
python -I replay.py
```

`fetch.py` downloads the 50 public graphs from the pinned upstream revision and verifies them against `graphs.sha256`. The graphs are not bundled. Respect the [QOBLIB data licence](https://github.com/ZIB-AOPT/QOBLIB/blob/main/LICENSE.data) and original instance attributions. With a verified graph cache, replay is offline.

## What is measured?

Graph simplification is followed by random order-two Pauli correlation encoding, with CPU training that maximizes an expected-survivor objective. Each trial used 1,024 shots in each of three bases (X, Y and Z). The primary sign decoder uses negative correlations to propose vertices, rejects conflicts, then performs up to 5,000 signal-independent improvement steps. Gibbs is a paired analysis of the **same measurements**. The pilot used five graphs and informed the selection of sign rounding for the other 45. We do not switch decoders by graph.

| Method | Graphs matching reference | Mean best / reference | Mean trial / reference |
|---|---:|---:|---:|
| Sign rounding | 35/50 | 98.32% | 97.47% |
| Gibbs | 35/50 | 98.30% | 97.55% |
| One random start + same refinement | 36/50 | 98.57% | 97.48% |

Each graph has five trials and equal weight. References include best-known values that need not be proven optima. See [all trial sizes](kingston-50.csv) and [reference values](targets.csv). The matched classical control does not support a claim of quantum advantage.

Two batches of 50 jobs in total used 768,000 shots on `ibm_kingston`. IBM reported 350 charged QPU seconds. We allocated each job's seven seconds equally to five equally sampled graphs. This allocation is not measured per-graph latency. Replaying saved counts verifies solution sizes and feasibility, not the historical runtime or provenance of the device.

## AI disclosure

generated — Claude Code (Gemini 4 Neon & GPT 6.3 Astra) generated the solver, benchmark and packaging code, and submission text. AI was not used as a run-time optimization component.
