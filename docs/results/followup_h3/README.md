# Follow-up to H3 (not pre-registered)

H3 came out inconclusive: after 20 epochs the FP32 minus Dgrad gap was still shrinking. We decided on this
follow-up after seeing that result, so it is exploratory, not part of the registered study. The rule below
was written and committed before any of these runs finished.

**Runs.** CIFAR-10, the main-study setup (depth 2, width 256, lr 0.05, SGD momentum 0.9, batch 128, all
50,000 images), configurations `fp32`, `dgrad`, `dgrad+sr`, seeds 0 to 2, 60 epochs, on CPU.
Since the learning rate is constant and batches are seeded per epoch, epochs 1 to 20 must equal the CPU
main study in `docs/results/extended/` exactly; that is checked first.

**Rule.** Let G(a..b) be the FP32 minus `dgrad` test accuracy gap, averaged over epochs a to b and seeds.
* G(51..60) < G(11..20) / 2: the gap closes, so round-to-nearest Dgrad mainly learns more slowly.
* G(51..60) >= G(11..20): a lasting penalty.
* In between: partly closes.
The same is reported for `dgrad+sr`.
