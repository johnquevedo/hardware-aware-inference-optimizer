# GPU Validation and Cost Record

## Final state

**Modal T4 validation complete. Metered list-price cost: USD $0.84501807.
Running containers: 0. Temporary volumes: 0.**

Google Cloud project `hwopt-gpu-jq-2026` remains blocked at
`GPUS_ALL_REGIONS limit=0.0 usage=0.0`; no GCP instance was created and its cost
is USD $0.00. The approved accelerator validation was instead executed as two
ephemeral Modal T4 apps. The first pass is retained as development evidence
because it exposed runtime defects. The corrected pass is the final GPU evidence.

## Cost gate

Official Modal pricing accessed 2026-07-25 lists a T4 at
**$0.000164/second**. The function requested one T4, four physical CPU cores,
and 16 GiB memory, with:

- a 7,200-second Modal function timeout;
- a 6,600-second benchmark subprocess timeout;
- a local 8,100-second watchdog covering setup and execution;
- one-container maximum scaling;
- a committed duplicate-run guard and no configured retries.

The conservative two-hour resource bound was **$3.08448**, below the hard USD
$5 cap. Both passes together accrued **$0.84501807** before Starter credits:

| Pass | Eligibility | CPU | Memory | T4 | Total |
|---|---|---:|---:|---:|---:|
| `ap-1fNao5kxIFFGNwdF3pCSYt` | development only | $0.06327556 | $0.03942477 | $0.18060555 | $0.28330588 |
| `ap-LUcMam9CY0uwKavis0hSDx` | final evidence | $0.11732120 | $0.07924482 | $0.36514617 | $0.56171219 |
| **Total** | | | | | **$0.84501807** |

Modal billing reports are before credits, so the invoiced amount may be lower.

Sources:

- <https://modal.com/pricing>
- <https://modal.com/docs/guide/billing>
- <https://modal.com/docs/guide/timeouts>
- <https://modal.com/docs/guide/gpu>

## Execution and termination

The corrected run used a Tesla T4 (15,360 MiB, compute capability 7.5), CUDA
13.3, PyTorch 2.13 NVIDIA 26.06, ONNX Runtime GPU 1.26.0, and TensorRT
11.0.0.114. It finished in 2,204.34 seconds.

After each archive was retrieved and its SHA-256 verified, the corresponding
ephemeral app was already stopped. Explicit stop checks returned:

- both apps `state=stopped`, `tasks=0`;
- `modal container list --json` → `[]`;
- the temporary artifact volume was deleted;
- `modal volume list --json` → `[]`.

Detailed cost, application IDs, hashes, and termination state are preserved in
`benchmarks/gpu-cost-and-termination.json`.
