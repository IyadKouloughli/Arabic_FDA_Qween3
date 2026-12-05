# FDA on a Pretrained Decoder (Qwen): Implementation Specification

Version 1. Audience: an AI or engineer who must implement this exactly, without asking questions.

## 1. Purpose and rules for the implementer

Goal: make a pretrained decoder-only language model (example: Qwen2.5-0.5B) aware of Arabic diacritics, without changing its tokenizer, vocabulary, layers or output head.

Hard rules:

1. Never resize or modify the original token embedding table or the lm\_head.
2. The new modules must start as an exact no-op: at step 0 the language-model loss must equal the loss of the unmodified base model.
3. Follow the tensor shapes in this document exactly.
4. Run every check in section 13 before any training.
5. Use the same factorize and encode functions at training time and at inference time.

## 2. The idea in plain words

A diacritized Arabic text contains two kinds of information: the letters, and the diacritics (short vowels, shadda, sukun, tanwin). The pretrained model knows letters and words very well, but it was trained mostly on text without diacritics. So we split every text into two streams:

- Surface stream: the letters only, with all diacritics removed. This is given to the original tokenizer and the original embedding table, exactly as the model expects.
- Diacritic stream: for every letter, one class out of 17 describing its diacritics (for example fatha, or shadda plus kasra, or none).

Example: the word كَتَبَ is split into the surface كتب and the diacritic classes \[fatha, fatha, fatha\].

The original tokenizer turns the surface into tokens. Each token owns some characters, so it also owns those characters’ diacritic classes. For each token we build one extra vector from its diacritics and add it to the normal token embedding. The extra vector starts at zero, so the model begins as the original pretrained model and slowly learns to use the diacritics.

No new tokens are added to the vocabulary. The diacritics have their own tiny lookup table that is used only on the input side.

## 3. Notation

- B: batch size. L: number of tokens in a sequence. d: hidden size of the model (896 for Qwen2.5-0.5B).
- S = 16: maximum number of diacritic slots per token (one slot per owned character, capped at 16).
- C = 17: number of diacritic classes.
- Input diacritic ids (diac\_in, shape \[B, L, S\]): 0 means padding slot, 1 to 17 means class id plus 1.
- Diacritic labels (diac\_labels, shape \[B, L, S\]): class id 0 to 16, and -100 means ignore.

## 4. The 17 diacritic classes

| Id | Marks on the letter | Unicode |
| --- | --- | --- |
| 0 | none | none |
| 1 | fatha | U+064E |
| 2 | damma | U+064F |
| 3 | kasra | U+0650 |
| 4 | sukun | U+0652 |
| 5 | shadda | U+0651 |
| 6 | tanwin fath | U+064B |
| 7 | tanwin damm | U+064C |
| 8 | tanwin kasr | U+064D |
| 9 | shadda + fatha | U+0651 U+064E |
| 10 | shadda + damma | U+0651 U+064F |
| 11 | shadda + kasra | U+0651 U+0650 |
| 12 | shadda + tanwin fath | U+0651 U+064B |
| 13 | shadda + tanwin damm | U+0651 U+064C |
| 14 | shadda + tanwin kasr | U+0651 U+064D |
| 15 | superscript alef | U+0670 |
| 16 | shadda + superscript alef | U+0651 U+0670 |

The superscript alef U+0670 is a diacritic: it is removed from the surface and has its own two classes (15 and 16, for example the alef in the word الرَّحْمَٰن). Any other combination that is not in the table above (for example fatha plus superscript alef) is mapped to class 0. If you later need every possible combination, replace the single class with three small heads: one for the vowel or tanwin, one for shadda, one for superscript alef. The order of the marks in the source text does not matter, because the combination is looked up as a set.

## 5. Step A: factorize the text

Input: one diacritized string. Output: the surface string and a list of class ids with exactly one entry per surface character (spaces and punctuation included, with class 0).

Algorithm: walk through the characters. If the character is a diacritic mark, add it to the mark set of the previous surface character (ignore it if there is no previous character). Otherwise append it to the surface and start an empty mark set. At the end convert each mark set to its class id using the table in section 4, with 0 for unknown combinations.

Do not apply any normalization (no alef unification, no NFC or NFKC) before this step.

## 6. Step B: tokenize the surface and align the diacritics

1. Load the original fast tokenizer of the model (it must support offset mappings).
2. Tokenize the surface string only, with add\_special\_tokens=False and return\_offsets\_mapping=True. Never tokenize the diacritized text.
3. For each token with character range (a, b) in the surface string, the token owns the characters in \[a, b) that no earlier token already owns. This rule matters because Qwen uses byte-level BPE, where one Arabic letter (two bytes) can be split over two tokens: the first token that touches the letter owns it.
4. The token’s input slots are the class ids plus 1 of its owned characters, in order, truncated to 16. The token’s labels are the class ids of the same characters.
5. If a token owns no character (rare), its input slots are \[1\] (a neutral slot) and its labels are empty (no loss).

Note that the surface string includes spaces. Qwen tokens often start with a space, so slot 0 of such a token is the space character (class 0). This is fine, as long as the same function is used everywhere.

Example with the surface كتب owned entirely by one token: input slots \[2, 2, 2\], labels \[1, 1, 1\].

## 7. Step C: build padded tensors

For a batch of encoded examples build:

- input\_ids \[B, L\]: padded with the tokenizer pad id (use 0 if there is none).
- attention\_mask \[B, L\]: 1 for real tokens, 0 for padding.
- diac\_in \[B, L, S\]: zeros, filled with each token’s input slots.
- diac\_labels \[B, L, S\]: filled with -100, then each token’s labels.

For lines of ordinary undiacritized Arabic text (used to avoid forgetting), set the input slots to \[1\] and all labels to -100. Do not use class 0 as a label here, because that would teach the model that words never have diacritics.

## 8. Step D: the diacritic embedding module (FDAEmbedding)

Parameters:

- diac: Embedding(18, d) with padding\_idx=0. Row 0 is zero. Other rows are normal(0, 0.02).
- pos: Embedding(16, d), normal(0, 0.02). It tells which character inside the token a slot belongs to.
- mlp: Linear(2d, d), GELU, Linear(d, d). The last Linear has weight and bias initialized to zero.

Forward, input diac\_ids \[B, L, S\]:

1. e = diac(diac\_ids) gives \[B, L, S, d\].
2. p = pos.weight expanded to \[B, L, S, d\].
3. h = mlp(concat(e, p)) gives \[B, L, S, d\]. This is the non-linear coupling of the diacritic and its position in the token.
4. Multiply h by the mask (diac\_ids != 0) so padding slots contribute nothing (zero-leakage masked summation).
5. Sum over the slot axis, giving \[B, L, d\].

Because the last layer is zero, the output is exactly zero at the start. This is the safety property that keeps the pretrained model intact.

## 9. Step E: the full model

Components: the pretrained causal LM (self.lm), the FDAEmbedding (self.fda), a slot embedding Embedding(16, d) (self.slot), and a diacritic head: Linear(d, d), GELU, LayerNorm(d), Linear(d, 17).

Forward pass:

1. emb = original token embedding of input\_ids, shape \[B, L, d\].
2. x = emb + fda(diac\_in). This is the fusion. Pass x to the model with inputs\_embeds=x, not input\_ids.
3. Language-model labels are input\_ids with padded positions set to -100. Hugging Face shifts them internally and returns the normal next-token loss.
4. Request output\_hidden\_states=True and take hidden\_states\[-1\] (shape \[B, L, d\], after the final norm in Qwen2).
5. Shift right by one position, with zeros at position 0, to get h\_prev where h\_prev\[t\] = h\[t-1\].
6. Build the context for token t: ctx = h\_prev + emb, plus the slot embedding for every slot: z = ctx\[:, :, None, :\] + slot.weight\[None, None\], shape \[B, L, S, d\].
7. Diacritic logits = head(z), shape \[B, L, S, 17\].
8. Diacritic loss = cross entropy of the logits against diac\_labels with ignore\_index=-100.

Why the shift: the diacritics of token t are part of the input at position t, so the hidden state h\[t\] has already seen them. Predicting them from h\[t\] would leak the answer. The hidden state h\[t-1\] has not seen them, and emb (the surface embedding of token t) is known, so h\[t-1\] plus emb(t) is a leak-free context.

## 10. Losses

total = lm\_loss + w \* diac\_loss, with w = 1.0 as the default. Lower w (0.3) if the language loss degrades, raise it if the diacritic loss stays flat.

## 11. Training procedure

Stage 1 (new modules only): freeze all parameters of self.lm. Train fda, slot and head. AdamW, learning rate 1e-3, weight decay 0.01, warmup of 3 percent of steps, 1 to 3 epochs over the diacritized data.

Stage 2 (everything): unfreeze self.lm. Learning rate 2e-5 for the base model and 2e-4 for the new modules. Cosine decay. Use bf16 autocast on GPU but keep the new modules in float32 if possible. If memory is tight, use LoRA on the attention projections of the base instead of full unfreezing.

Data mix: diacritized corpora are small, so mix about 20 to 30 percent diacritized lines with 70 to 80 percent ordinary undiacritized Arabic lines (see section 7 for how to build those). Optionally, with probability 0.1 per sequence, replace diac\_in by the neutral slot \[1\] while keeping the labels, so the model also works when diacritics are missing from the input.

Memory note: the diacritic head works on a \[B, L, 16, d\] tensor. If memory is short, use S = 8, a smaller batch, or compute the head only on tokens that have at least one label.

## 12. Inference

Generation of diacritized text: at every step the LM predicts the next surface token; then the diacritic head, fed with the previous hidden state and the new token’s embedding, predicts that token’s slots by argmax. The token and its predicted diacritics are then fed back as the next input.

Diacritizing a given undiacritized sentence: tokenize the surface with the original tokenizer, then loop over t = 0 to L-1. At step t run the model on tokens 0 to t-1 with their already predicted diacritics, take the last hidden state (zeros for t = 0), add emb(t), compute the head and take the argmax for each owned character of token t. Finally rebuild the text by inserting the marks of each predicted class after each surface character.

Known limitation: a causal model sees only the left context, but the correct diacritic of a word often depends on the following words (case endings). For best diacritization accuracy, fine-tune with bidirectional attention (for example by passing a full attention mask instead of the causal mask), or give the whole undiacritized sentence as a prefix and generate the diacritics afterwards.

## 13. Validation checklist (all must pass before training)

1. Alignment: for 10,000 random lines, every surface character is owned by exactly one token, and the number of labels in a line equals the surface length (up to the cap of 16 slots per token).
2. Round trip: rebuilding text from the surface characters and their class ids gives back the original line, for lines that only use the 15 known combinations.
3. Zero start: at step 0, lm\_loss of the wrapped model equals the loss of the plain base model on the same batch (difference below 1e-5).
4. Gradients: after one backward pass in stage 1, the base parameters have no gradient and fda.mlp\[2\].weight has a non-zero gradient.
5. No leakage: change the values of diac\_in at position t and confirm that diac\_logits at position t do not change.
6. Shapes: assert the shapes written in section 3 and section 9 inside the forward function.

## 14. Common errors to avoid

- Adding the diacritics to the tokenizer vocabulary or resizing the embedding matrix. This changes the tied lm\_head.
- Tokenizing diacritized text instead of the surface. It explodes the sequence length and the tokens become unknown to the model.
- Normalizing the text before factorize. It shifts the character offsets.
- Adding a LayerNorm or a randomly initialized projection after the fusion. It breaks the pretrained input scale.
- Predicting token t’s diacritics from h\[t\] instead of h\[t-1\]. This leaks the labels.
- Using class 0 as the label for undiacritized lines.
- Passing both input\_ids and inputs\_embeds to the model.
- Using a slow tokenizer, which gives no offset mapping.

## 15. Reference implementation

The code below follows this specification. The factorize and encode functions were smoke-tested on a sample sentence. The model part was not executed (no PyTorch in the test environment), so complete the checks of section 13 first.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

FATHA, DAMMA, KASRA = chr(0x064E), chr(0x064F), chr(0x0650)
SUKUN, SHADDA = chr(0x0652), chr(0x0651)
TANW_F, TANW_D, TANW_K = chr(0x064B), chr(0x064C), chr(0x064D)
SUP_ALEF = chr(0x0670)
MARKS = {FATHA, DAMMA, KASRA, SUKUN, SHADDA, TANW_F, TANW_D, TANW_K, SUP_ALEF}
COMBOS = [
    frozenset(),
    frozenset({FATHA}), frozenset({DAMMA}), frozenset({KASRA}),
    frozenset({SUKUN}), frozenset({SHADDA}),
    frozenset({TANW_F}), frozenset({TANW_D}), frozenset({TANW_K}),
    frozenset({SHADDA, FATHA}), frozenset({SHADDA, DAMMA}), frozenset({SHADDA, KASRA}),
    frozenset({SHADDA, TANW_F}), frozenset({SHADDA, TANW_D}), frozenset({SHADDA, TANW_K}), frozenset({SUP_ALEF}), frozenset({SHADDA, SUP_ALEF}),
]
COMBO2ID = {c: i for i, c in enumerate(COMBOS)}
N_CLS, MAX_SLOTS = len(COMBOS), 16


def factorize(text):
    surface, marks = [], []
    for ch in text:
        if ch in MARKS:
            if surface:
                marks[-1].add(ch)
        else:
            surface.append(ch)
            marks.append(set())
    return ''.join(surface), [COMBO2ID.get(frozenset(m), 0) for m in marks]


def encode(tok, text, max_slots=MAX_SLOTS):
    surface, cls = factorize(text)
    enc = tok(surface, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    owner = [-1] * len(surface)
    in_slots, labels = [], []
    for t, (a, b) in enumerate(offs):
        own = [c for c in range(a, b) if owner[c] == -1]
        for c in own:
            owner[c] = t
        own = own[:max_slots]
        if own:
            in_slots.append([cls[c] + 1 for c in own])
            labels.append([cls[c] for c in own])
        else:
            in_slots.append([1])
            labels.append([])
    return ids, in_slots, labels


def collate(batch, pad_id, max_slots=MAX_SLOTS):
    L, B = max(len(b[0]) for b in batch), len(batch)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn = torch.zeros(B, L, dtype=torch.long)
    diac_in = torch.zeros(B, L, max_slots, dtype=torch.long)
    diac_lab = torch.full((B, L, max_slots), -100, dtype=torch.long)
    for i, (ids, sl, lb) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        attn[i, :n] = 1
        for t in range(n):
            diac_in[i, t, :len(sl[t])] = torch.tensor(sl[t])
            if lb[t]:
                diac_lab[i, t, :len(lb[t])] = torch.tensor(lb[t])
    return dict(input_ids=input_ids, attention_mask=attn,
                diac_in=diac_in, diac_labels=diac_lab)


class FDAEmbedding(nn.Module):
    def __init__(self, d, n_cls=N_CLS, slots=MAX_SLOTS):
        super().__init__()
        self.diac = nn.Embedding(n_cls + 1, d, padding_idx=0)
        self.pos = nn.Embedding(slots, d)
        nn.init.normal_(self.diac.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.diac.weight[0].zero_()
        self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, diac_ids):
        e = self.diac(diac_ids)
        p = self.pos.weight[None, None].expand_as(e)
        h = self.mlp(torch.cat([e, p], dim=-1))
        return (h * (diac_ids != 0).unsqueeze(-1)).sum(dim=2)


class QwenFDA(nn.Module):
    def __init__(self, name='Qwen/Qwen2.5-0.5B', n_cls=N_CLS,
                 slots=MAX_SLOTS, diac_weight=1.0):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        d = self.lm.config.hidden_size
        self.fda = FDAEmbedding(d, n_cls, slots)
        self.slot = nn.Embedding(slots, d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                  nn.LayerNorm(d), nn.Linear(d, n_cls))
        self.n_cls, self.diac_weight = n_cls, diac_weight

    def freeze_base(self, freeze=True):
        for p in self.lm.parameters():
            p.requires_grad = not freeze

    def forward(self, input_ids, attention_mask, diac_in, diac_labels=None):
        emb = self.lm.get_input_embeddings()(input_ids)
        x = emb + self.fda(diac_in)
        lm_labels = input_ids.masked_fill(attention_mask == 0, -100)
        out = self.lm(inputs_embeds=x, attention_mask=attention_mask,
                      labels=lm_labels, output_hidden_states=True)
        h = out.hidden_states[-1]
        h_prev = F.pad(h[:, :-1], (0, 0, 1, 0))
        z = (h_prev + emb).unsqueeze(2) + self.slot.weight[None, None]
        logits = self.head(z)
        loss, diac_loss = out.loss, None
        if diac_labels is not None:
            diac_loss = F.cross_entropy(logits.reshape(-1, self.n_cls),
                                        diac_labels.reshape(-1), ignore_index=-100)
            loss = loss + self.diac_weight * diac_loss
        return dict(loss=loss, lm_loss=out.loss,
                    diac_loss=diac_loss, diac_logits=logits)
```

Usage:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
data = [encode(tok, line) for line in open('diacritized.txt', encoding='utf-8')]

model = QwenFDA().cuda()
model.freeze_base(True)
batch = collate(data[:8], tok.pad_token_id or 0)
batch = {k: v.cuda() for k, v in batch.items()}
out = model(**batch)
out['loss'].backward()
```

## 16. Optional variant: concat-projection fusion

If you prefer the paper’s concat-projection form, use x = W · \[emb ; diac\_vec\] with W of shape \[d, 2d\] initialized as \[I | 0\] (identity on the first half, zeros on the second), no LayerNorm after it, and keep the rest of the pipeline unchanged. At step 0 it is identical to the residual version, so the zero-start check in section 13 must still pass.
