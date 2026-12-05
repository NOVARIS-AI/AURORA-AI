# AURORA local chat

Start a terminal chat using a trained local checkpoint:

\`\`\`bash
python scripts/chat.py --checkpoint checkpoints/aurora-0.1.pt
\`\`\`

Type a message and press Enter. Type \`/exit\` to quit. Previous turns are
included in a bounded text prompt; configure the number with \`--history-turns\`.

## Capability limitations

The chat interface is not a capability upgrade by itself. The baseline is a
small randomly initialised decoder-only Transformer trained to predict UTF-8
bytes. It has no dedicated end-of-turn token, no instruction-tuning stage,
and no demonstrated dialogue competence yet. A model trained on ordinary
prose may produce incoherent replies. A tiny greeting corpus is not enough
to establish general conversation ability.

Reliable dialogue requires a suitably large, rights-cleared dialogue or
instruction corpus, a sound training recipe, and held-out conversational
evaluations. This interface has no canned "Hi" response and makes no external
AI-provider API calls.
