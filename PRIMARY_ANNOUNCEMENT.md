# Primary article on GaussW: announcement

- **Outlet:** Primary (theprimary.com)
- **Interview:** [PRIMARY_INTERVIEW.md](PRIMARY_INTERVIEW.md)
- **Article:** https://theprimary.com/ai-tech/2026-12-24/gaussw-neural-network-optimizer-memory-outliers
- **Paper:** https://arxiv.org/abs/2612.23077

---

Excited to share that Primary has written about my research on GaussW, a new optimizer for training neural networks.

The idea: optimizers like AdamW set each weight's step size from its gradient history, which needs a second memory buffer as large as the model. GaussW uses a different signal, where the weight sits in its own tensor. Steps that push a weight further out from the mean are damped by a Gaussian of its z-score, and steps back toward the mean are never slowed.

What I found on small models:
🔹 Half of AdamW's optimizer memory (one buffer instead of two)
🔹 Weight distributions stay close to initialisation, with far fewer outliers
🔹 Smaller loss increase under 4-bit quantization (0.006 vs 0.025 for AdamW on a small GPT)
🔹 Accuracy tied with AdamW in a pre-registered confirmation, and better than SGD with momentum

I've also reported where it falls short: on single-pass language model training, AdamW is still better, and fine-tuning needs a per-coordinate step cap. The big open question is whether these benefits hold at scale.

📰 Article: https://theprimary.com/ai-tech/2026-12-24/gaussw-neural-network-optimizer-memory-outliers
📄 Paper: https://arxiv.org/abs/2612.23077
💻 Code: https://github.com/mirfan899/gaussw-optimizer

Feedback and collaboration welcome, especially from anyone who can test it on larger models.

#MachineLearning #DeepLearning #Optimization #LLM #Quantization #AIResearch
