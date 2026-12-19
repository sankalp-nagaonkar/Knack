# What we're building

Give someone who already talks to an AI assistant a small model for a repeated decision. They should be able to try it, see the mistakes and leave with a file that works on their own computer. No new account. No coding, data science or separate dashboard required.

**First proof:** “Sort my support messages.” Find a suitable source in one chosen folder or use a named, licensed example. With no past decisions, collect a few real labels and ask for more when necessary. Estimate quality on messages not used for training or candidate selection. Save the winner, the evidence and a way to use it outside Knack. In a new conversation, sort another batch without calling a chat model for each row.

- The assistant translates plain English; Knack is the local executor, not a second chatbot.
- Only the user or an identified dataset supplies ground truth. Never train on a subscription's generated answers by default. An uncertain decision should invite review.
- Start on CPU. No background services, recordings, mandatory weights or cloud. Ask before any private data transfer, large download or paid compute; don't imply support for untested clients or providers.
- Keep recipes and compute providers separate. Optional CPU recipes now cover no-training text suggestions from a configured base, a small supervised decision model and fixed-choice image adapters. These are not substitutes for independent tests on real data. A later provider integration would need an explicit estimate and approval. The default demo is not an LLM fine-tune.
