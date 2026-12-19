# Primary News interview — GaussW

- **Outlet:** Primary (theprimary.com)
- **Reporter:** Austin Livingston, Senior Reporter
- **Draft headline:** "Neural network weights could regulate their own steps without extra memory buffers"
- **Answered:** 19 Dec 2026 (written, quoted verbatim)
- **Expected publication:** week of 21 Dec 2026
- **Paper:** https://arxiv.org/abs/2612.23077

---

## Q1. Walk me through the intuition behind leaving inward-facing steps unscaled: what dynamic breaks if weights returning toward the tensor mean receive even slight resistance?

If you damp every step of an outlier, you create a trap. As training goes on, most weights in a tensor settle down and the tensor's standard deviation shrinks. The weights that are still far out then get even larger z-scores, so their steps shrink further, and they stop moving in either direction. They freeze far from where the loss wants them. I saw this in testing with a 'damp both directions' mode. So GaussW only slows steps that push a weight further out, and steps back toward the mean are never slowed. Outliers can always come back. Damping is not blocking, though: an outward step is reduced, not removed, so outliers can still grow, just much more slowly.

## Q2. What determined your choice of tau values across architectures, and how sensitive is convergence to this parameter when training dynamics shift?

I tuned tau over just two values, 1 and 2. Tau = 1 was best on the character-level GPT, and tau = 2 was best on CIFAR-10 and SST-2. On each task the other value was clearly worse, so tau has to be tuned like the learning rate. It is not a set-and-forget setting. Removing the Gaussian completely (tau = infinity) was worse at every learning rate I tried when training from scratch. One thing that changes its effect is the starting weights: pretrained DistilBERT already has very heavy-tailed weights, with a max z-score above 200. That inflates the standard deviation and weakens the damping on moderate weights. I did not study tau schedules or how tau should change during training in the paper.

## Q3. Help me square the transient memory overhead: during the in-place z-score calculation, what was the measured peak memory footprint compared to AdamW's persistent buffers?

I measured the optimizer memory directly, by counting every tensor each optimizer keeps after a step. On the 12.4 MB character-level GPT, AdamW keeps 24.9 MB of state and GaussW keeps 12.4 MB. On the CIFAR-10 CNN it is 4.3 MB against 2.1 MB, and on DistilBERT 510.8 MB against 255.4 MB. GaussW keeps exactly one buffer, the same as SGD with momentum, so its optimizer state is half of AdamW's on every model. With weights and gradients included, static training memory drops from 4P to 3P in fp32, a 25% cut. For a 7B-parameter model with fp32 state, that is 28 GB of optimizer state instead of 56 GB. The z-score step does create temporary tensors, but only the size of the one parameter tensor being updated, and I use in-place operations to keep that small. They are freed straight after, so they don't add a persistent buffer. I didn't separately profile peak GPU memory with activations, and a fused kernel could remove those temporaries completely.

## Q4. You reported validation losses of 1.448 for GaussW and 1.496 for AdamW across two to three seeds; what was the run-to-run variance across those seeds?

The sample standard deviation was 0.001 for GaussW and 0.003 for AdamW, over 2-3 seeds. The 95% interval for the difference was -0.056 to -0.040. But those numbers come from exploratory runs where settings were chosen on the same metric I reported, so they are optimistic. When I repeated it under a pre-registered protocol, choosing settings on held-out data and using 8 fresh seeds, the advantage disappeared. The difference was +0.001, with an interval from -0.013 to +0.015. The honest reading is that GaussW ties AdamW on that task, it doesn't beat it.

## Q5. Given that the confidence intervals span zero across the confirmed benchmarks, what experimental result on larger models would convince you that GaussW fundamentally cannot substitute for AdamW?

For general use, my own results already point that way: no version of GaussW I tested beat AdamW overall. The clearest test at scale would be single-pass pretraining of a real language model, where a lower loss can only come from faster learning, not regularisation. Both optimizers would need equal tuning budgets and enough seeds. If AdamW still wins by a clear margin there, and the gap doesn't shrink as the model grows, GaussW isn't a replacement. I would also compare against Adam-mini and Lion, which save memory in other ways. The open question I care about more is whether the quantization benefit survives at scale, because that may matter even if loss is only tied.

## Q6. Where does the single-buffer approach stop holding up: what is it about single-pass training that gives AdamW's second-moment buffer an irrecoverable advantage?

I'd be careful with 'irrecoverable'. I showed a gap, not that it can never be closed. On the one-pass TinyStories model, AdamW reached a test loss of 0.690 against 0.734 for GaussW, and the training losses show the same gap. So this is about fitting the data, not overfitting. On the small GPT, which overfits, GaussW's tie may have partly come from a regularisation effect that doesn't help in one-pass training. My working explanation is that Adam's second moment gives each weight a step scaled to its own gradient history, while GaussW's steps are uniform within a group apart from the damping. A variant that normalises gradients before the momentum cut the gap roughly in half but did not close it, so gradient scale explains part of the gap, not all of it. That is a hypothesis, not something I proved.

## Q7. What assumption failed when DistilBERT diverged on SST-2 at standard learning rates, and how did you realize coordinate clipping was the missing piece?

The assumption that failed was that normalising the momentum keeps every weight's step near the learning rate, as Adam's does. Normalisation fixes the average step size across a row, not the step of each weight. In fine-tuning, gradients land on very few coordinates, so one weight can take a step up to the square root of the row size times the learning rate. At AdamW's learning rate, GaussW first learned and then collapsed to chance. Two clues pointed to this. Removing the Gaussian gave the same failure, so the damping wasn't the cause. And switching from per-tensor to per-row normalisation helped, because only a few embedding rows get gradients in each batch. I then tested the explanation directly: capping each coordinate's step kept training stable at AdamW's learning rate and reached 90.8%. The cap does add another hyperparameter.
