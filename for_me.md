# GOAL: 
Make a pretrained decoder-only LLM (Qwen/Qwen3-4B-Base, 36 layers, hidden_size = 2560, vocab 151,936) aware of Arabic diacritics—able to both predict diacritics on plain Arabic text and generate diacritized Arabic—without changing its tokenizer, vocabulary, embed_tokens, or lm_head.

# DATA:
combine diacritized corpora (to teach diacritization) with plain undiacritized Arabic (to prevent language-modeling forgetting and ensure the model sees UNK_IN prompts during training, matching inference).

    - Diacritized (train_diac.txt): 83,838 lines / 4,994,060 words across:
        hadith_clean: 26,790 lines (1,793,923 words)
        tashkeela_clean: 45,803 lines (2,200,098 words)
        msa_clean: 11,245 lines (1,000,039 words)
    - Plain Arabic (train_plain.txt): 27,886 lines / 2,500,083 words (~33% of total words, matching the spec's 30–50% T4/L4 recommendation).
    - Validation (val_diac.txt): 1,050 lines (350 each from Hadith, Tashkeela, and MSA).
    - Cleaning rules applied: strict Arabic-only (no foreign scripts/digits), min_words = 4, min_mark_ratio = 0.65, zero bare 3+ letter words, and zero overlap with validation/eval sets.

    We only keep lines where at least 65% of the letters have a diacritic mark.
    Why 65% instead of 100%? Even in 100% properly diacritized Arabic, many letters naturally have no mark (for example: long vowels ا, و, ي, or the ا in ال). So clean vocalized Arabic usually has ~65%–85% marked letters, whereas half-diacritized internet text has far less.
    On top of the 65% rule, require_zero_bare_3plus_letter_words: true rejects any line that contains a word of 3+ Arabic letters with zero diacritics (after first auto-vocalizing fixed Hadith phrases like صلى الله عليه وسلم and رضي الله عنه).

# PREPROCESSING PIPELINE:
The exact same factorize → align_slots → encode pipeline is used in training and inference:

Step 1: factorize(text) — Split letters and marks
First we run Unicode NFC normalization (this keeps letters like أ, إ, آ as single characters instead of splitting the hamza off).
We walk character by character:
Ignore tatweel (ـ).
Put every letter/space/punctuation into surface.
Put every diacritic mark into a set attached to the letter before it, then look up that set in our 17-class table (0 = none, 1 = fatha, 2 = damma, 3 = kasra, ..., 16 = shadda + superscript alef).
Result for كَتَبَ:
surface = "كتب" (3 characters, zero diacritics!)
cls = [1, 1, 1] (because 1 = fatha)
Step 2: align_slots(tok, surface) — Match Qwen's tokens to the letters
Qwen's tokenizer only sees surface ("كتب"). It never sees diacritics.
Suppose Qwen's tokenizer turns "كتب" into 1 token (say token ID 12345) covering character positions 0 to 3 (ك, ت, ب).
align_slots records that this token owns 3 characters: [0, 1, 2].
(Edge case: Qwen uses byte-level BPE, so sometimes a single 2-byte Arabic letter is split across two tokens t1 and t2. We assign that letter to t2 — the last token that completes the letter — so training matches step-by-step text generation.)
Step 3: encode(...) — Convert into numbers for the model

Now we fill the S = 16 slots for that token (12345):

char_ids (which letter is in each slot? 0 = empty/pad, 1 = punctuation/non-Arabic, 2..44 = Arabic letters): [id('ك'), id('ت'), id('ب'), 0, 0, ..., 0] (16 numbers total)
If plain=False (diacritized training text كَتَبَ):
diac_in (input diacritics fed into the model): We shift class IDs by +1 so 0 can be reserved for padding: [2, 2, 2, 0, 0, ..., 0] (here 2 = fatha + 1; 1 would mean explicit none, 18 = OTHER, 19 = UNK_IN).
diac_labels (ground-truth answers the model must predict): [1, 1, 1, -100, -100, ..., -100] (-100 tells PyTorch to ignore empty padding slots and punctuation).
If plain=True (plain training text كتب, or inference on undiacritized text):
diac_in: [19, 19, 19, 0, 0, ..., 0] (19 = UNK_IN, meaning "diacritic is missing/unknown").
diac_labels: [-100, -100, -100, ..., -100] (no diacritic loss on plain text; only normal next-token prediction loss).

1. align_slots(tok, surface) — How it works & what the numbers mean

Suppose our input text is كَتَبَ الْوَلَدُ. First, factorize strips the marks and gives:

surface = "كتب الولد" (9 characters, indexed 0 to 8):
0: ك, 1: ت, 2: ب, 3: ' ' (space), 4: ا, 5: ل, 6: و, 7: ل, 8: د
cls = [1, 1, 1, 0, 0, 4, 1, 1, 2] (1=fatha, 0=none, 4=sukun, 2=damma)

Now align_slots(tok, surface) runs Qwen's tokenizer on "كتب الولد" and asks for offset_mapping (which character range (a, b) in surface each token covers). Suppose Qwen splits it into 3 tokens:

Token 0 ("كتب"): character range (0, 3) → characters 0, 1, 2 (ك, ت, ب)
Token 1 (" ال"): character range (3, 6) → character 3 is ' ' (space, skipped!), 4, 5 (ا, ل)
Token 2 ("ولد"): character range (6, 9) → characters 6, 7, 8 (و, ل, د)

Does the slot contain 0 1 2 3 4?

token_chars stores the actual character positions in surface for each token:
token_chars[0] = [0, 1, 2]
token_chars[1] = [4, 5] (index 3 was skipped because it's a space)
token_chars[2] = [6, 7, 8]
Inside each token, the slot index s is 0, 1, 2, ...:
For Token 2 ([6, 7, 8]): slot s=0 is surface[6] ('و'), slot s=1 is surface[7] ('ل'), slot s=2 is surface[8] ('د').
Any remaining slots up to 15 are empty padding (0).

(If a token is only spaces, token_chars[t] is [].)

2. Why S = 16 in encode? Did we choose it?

Yes, MAX_SLOTS = 16 is a design choice we picked.

PyTorch batches must be rectangular: every token in [B, L, S] has to have the exact same number of slot columns S.
In Arabic, most Qwen tokens are 1 to 6 letters long, and almost never more than 16 non-space characters. Choosing 16 gives plenty of room without wasting GPU memory. If a rare token ever has more than 16 characters, align_slots caps it at 16.
3. char_ids, labels, and diac_in in encode

Yes, your understanding of all three is right—here is how they fit together for Token 0 ("كتب", owning [0, 1, 2]):

char_ids: An ID for each character in the token from our 45-character vocabulary (CHAR2ID):

0 = padding (or empty-owned token)
1 = non-Arabic character (punctuation, digits, Latin)
2..44 = the 43 Arabic letters (ء to ي + ٱ)
For "كتب": [CHAR2ID['ك'], CHAR2ID['ت'], CHAR2ID['ب'], 0, 0, ..., 0]

diac_labels (called labels inside encode): The ground-truth diacritic class (0..16) the model must predict for each Arabic letter slot.

-100 means "ignore this slot in the loss" (used for padding slots, punctuation/non-Arabic ch_id < 2, OTHER, and plain=True text).
For "كَتَبَ": [1, 1, 1, -100, -100, ..., -100] (1 = fatha).

diac_in: The input diacritic IDs (0..19) fed into FDAEmbedding for each character slot of the token.

4. What does plain mean?
plain=False: The text has diacritics (e.g., from train_diac.txt or evaluation gold text). We know the marks, so diac_in gets the real diacritics (unless dropped/corrupted during training) and diac_labels gets the target classes 0..16.
plain=True: The text has no diacritics (from train_plain.txt during training, or an undiacritized user prompt at inference time). Because there are no marks to learn from, diac_labels is all -100, and diac_in is filled with UNK_IN (19).
5. Why do we add + 1 (cls[c] + 1) when plain=False?

Because 0 is reserved for padding in diac_in!

In FDAEmbedding, padding_idx=0 tells the model "there is no character in this slot, skip it."
In diac_labels, class 0 means none ("this letter exists, and it has no diacritic").
If we didn't add 1 in diac_in, then a real letter with none (0) would look identical to an empty padding slot (0) and get skipped!
So adding + 1 shifts everything in diac_in cleanly:
0 = padding (skip)
1 = explicit none (0 + 1)
2..17 = diacritic classes 1..16 (e.g., fatha is 1 + 1 = 2)
18 = OTHER_IN
19 = UNK_IN
6. What does UNK_IN (19) mean?

UNK_IN means "unknown / missing diacritic" (neutral input). It is intentionally separate from 1 (none):

1 (none) tells the model: "I know for sure this letter has NO diacritic."
19 (UNK_IN) tells the model: "The diacritic is hidden / not provided."

We put 19 (UNK_IN) in diac_in whenever:

plain=True (undiacritized text / inference prompt),
dropout hides a sequence or token during training (drop_p / tok_drop_p),
mode='bidirectional',
or the slot is non-Arabic (ch_id < 2) or an empty-owned token.
7. What does OTHER mean?

Yes, exactly: OTHER (17 inside factorize, OTHER_IN = 18 in diac_in) means the letter has a valid Unicode Arabic combining mark (or combination of marks) that is NOT in our 17-class table—for example, rare Quranic tajwid/pause marks (U+06D6–U+06ED, U+06E1) or an unusual combo like fatha + superscript alef.

Instead of wrongly labeling it 0 (none), factorize marks it OTHER:
diac_in gets 18 (OTHER_IN).
diac_labels gets -100 so the loss ignores it.

# WHAT IS NEW IN THE ARCHITECTURE AND HOW IT WORK:
What happens before FDAEmbedding?
Normally, Qwen takes input_ids ([B, L]) and looks up each token ID in its own frozen table (embed_tokens, which has 151,936 rows of 2560 numbers).
That gives emb (shape [B, L, 2560]).
emb knows which word/subword this is (كتب), but it has ZERO information about diacritics.
Why can't we just change embed_tokens?

Rule 1 says we must keep Qwen's original vocabulary and embed_tokens completely frozen so we don't break Qwen's pretrained knowledge. So instead, we build a second vector (also 2560 numbers per token) that carries the diacritic information, and add it to emb:
𝑥
=
emb
+
FDA
(
diac_in
,
char_ids
)
x=emb+FDA(diac_in,char_ids)

Why do we need 3 lookup tables inside FDAEmbedding?

Remember: one Qwen token can contain multiple letters (e.g., كتب has 3 letters, and each letter has its own diacritic). You can't just look up "one diacritic per token" — you have to combine the diacritics of all letters inside that token!

For every real letter slot s inside token t, FDAEmbedding looks up 3 small tables (each returning a 2560-number vector):

diac (20 × 2560): "Which diacritic is on this letter?" (e.g. fatha, shadda+kasra, or UNK_IN=19).
pos (16 × 2560): "Which position inside the token is this letter?" (1st letter s=0, 2nd letter s=1, 3rd letter s=2...).
Why is pos needed? Without pos, a token with [fatha, damma, kasra] would look identical to [kasra, damma, fatha].
char (45 × 2560): "Which Arabic letter is sitting in this slot?" (ك vs ت vs ب).
Why is char needed? So the module knows which letter carries which diacritic (and this same char table is reused at the output head when predicting diacritics).
How do those 3 tables turn into ONE vector for the token?
For each real letter slot s (ignoring 0 padding slots):
Look up diac (2560), pos (2560), and char (2560).
Glue them side-by-side (concat) into one vector of length 3 × 2560 = 7680.
Pass that 7680 vector through a small 2-layer neural network (mlp: 7680 → 2560 → 2560) to mix the three pieces of information back down to size 2560.
Sum the resulting 2560 vectors for all letters belonging to token t (index_add_).
Now token كتب has one 2560-number vector representing all of its letters + their positions + their diacritics.
Add it to emb (x = emb + fda_out).
Because the last layer of mlp is initialized to all zeros, at step 0 fda_out = 0, so x = emb and Qwen behaves identically to the original pretrained model before slowly learning to use the diacritic signal.

# NOTES:
1. The 4 vocabularies / lookup tables

Yes, that is almost exact, with one small detail on the position table:

Qwen's original token table (embed_tokens): 151,936 rows (frozen).
Diacritic table (diac): 20 rows (0 = pad, 1 = none, 2..17 = the 16 mark classes, 18 = OTHER_IN, 19 = UNK_IN).
Character table (char): 45 rows (0 = pad/empty, 1 = non-Arabic, 2..44 = Arabic letters). This table is shared between the input (FDAEmbedding) and the output head (head_logits).
Position tables (16 rows each):
pos (16 rows) inside FDAEmbedding (for the input side).
slot (16 rows) inside QwenFDA (for the output head).
2. Is char redundant with Qwen's embed_tokens?

No, it is not redundant, for two important reasons:

Qwen's emb is one vector for the whole token, not letter-by-letter: For a token like "كتب", emb is a single 2560-number vector for the whole chunk. Inside FDAEmbedding, we process each letter slot separately before summing them. Knowing "slot 0 is ك with fatha, slot 1 is ت with fatha, slot 2 is ب with fatha" lets the MLP bind each diacritic to its specific letter (especially since Qwen's emb is frozen!).
At the output (head_logits), char is critical: When predicting diacritics for token t, ctx[b, t] is one vector for the whole token. Adding slot(s) tells the head which position (0, 1, 2...), and adding char(char_id) tells the head which letter sits there (for example, ا and ت have completely different valid diacritics).

Also, because FDAEmbedding's final linear layer starts at zero, it adds 0 to emb at step 0 and only learns the missing diacritic/morphology signal.

3. Stage 1: What happens in forward/backward, and what does it learn?
Forward pass:
emb = embed_tokens(input_ids)
x = emb + fda(diac_in, char_ids)
x goes through all 36 layers of Qwen3. We tap 3 layer depths (layers 11, 23, and 36) and combine them using learned layer_weights into h_feat.
Build ctx (from previous h_feat + normalized emb), and pass ctx + slot + char into self.head to predict the 17 diacritic classes. Meanwhile, lm_head computes the normal next-token loss.
Backward pass (freeze_base(True)):
Frozen: All of self.lm (embed_tokens, all 36 transformer layers, and lm_head).
Updated: Not just the lookup tables, but all four new FDA components:
fda (diac, pos, char, and the mlp)
layer_weights (the 3 weights mixing layers 11, 23, 36)
slot (the 16-row position table for the output head)
head (Linear → GELU → LayerNorm → Linear(d, 17) that predicts the diacritics)
What Stage 1 teaches: It teaches the new modules to "speak Qwen's language":
On the input side (fda), it learns how to pack diacritics into vectors that Qwen's frozen 36 layers already understand.
On the output side (layer_weights, slot, head), it learns how to read Qwen's frozen hidden states and extract the right diacritic for each letter.
Doing this first prevents big random gradients from an untrained head from damaging Qwen's pretrained weights.
4. Stage 2 (QLoRA): How it works, what updates, and why we do it
One important correction: QLoRA is not an input embedding. QLoRA attaches small low-rank matrices (A and B, rank r=16) to the linear layers inside the 36 transformer blocks—specifically attention (q_proj, k_proj, v_proj, o_proj) and MLP (gate_proj, up_proj, down_proj). During the forward pass inside each transformer layer, QLoRA computes:
output
=
𝑊
frozen
𝑥
+
LoRA
(
𝑥
)
output=W
frozen
	​

x+LoRA(x)
Backward pass (freeze_base(False)):
Frozen: The 4-bit base Qwen weights, embed_tokens, and lm_head stay frozen.
Updated: Both the lora_ matrices and all the FDA modules (fda, slot, head, layer_weights) continue updating together.
Why do Stage 2 & what does it teach? In Stage 1, Qwen's 36 layers were frozen—they were originally trained mostly on undiacritized text, so they couldn't change how they attend to words. In Stage 2, QLoRA lets the 36 layers gently adapt their attention and internal representations so they can actively use the input diacritics and produce much better features for predicting the next diacritics.
5. How does the model predict diacritized text? Is there a head after softmax?

No, the diacritic head is NOT after Qwen's vocabulary softmax—it is a separate head (self.head) that reads the hidden states (ctx).

Depending on what you ask the model to do:

Diacritizing plain Arabic text (diacritize_causal):

lm_head (the 151,936-word softmax) is not used at all.
The model goes token by token (t = 0, 1, ..., L-1):
Take h_prev (summary of tokens 0..t-1) + normalized emb[t] (current token t) → this gives ctx_t.
For each Arabic letter slot s inside token t, feed ctx_t + slot(s) + char(char_id) into self.head (Linear → GELU → LayerNorm → Linear(d, 17)).
self.head outputs 17 scores (one per diacritic class). Take argmax to pick the winning diacritic for each letter.
Feed those predicted diacritics into fda and run token t through Qwen to update the KV cache (h_prev) for token t + 1.
Finally, rebuild_text attaches the predicted Unicode marks onto surface.

Generating new diacritized Arabic (generate_diacritized):

Here both heads work together at every step:
lm_head (with softmax / sampling) predicts the next surface token (e.g., "الولد").
self.head predicts the diacritics for each letter inside that newly generated token.
Both the token (emb_next) and its predicted diacritics (fda(diac_next)) are fed into Qwen to generate the next token!

# -----------

1. What are the 3 layer depths (11, 23, 36) and layer_weights → h_feat?

Qwen3 has 36 transformer layers stacked one after another:

Early/middle layers often preserve more local spelling & morphology details.
The very last layer (36) is heavily tuned for predicting the next word, which can sometimes wash out fine letter-level details needed for diacritics.

So instead of reading only the final layer, we place 3 lightweight hooks to tap the hidden states at 3 depths:

Layer 11 (~1/3 of the way through)
Layer 23 (~2/3 of the way through)
Layer 36 (the final last_hidden_state)

Each of those 3 tensors ([B, L, 2560]) is normalized with F.layer_norm so they are on the same scale. Then layer_weights (just 3 trainable numbers, turned into weights that sum to 1.0 via softmax, e.g., 0.2, 0.5, 0.3) takes a weighted average of the 3 layers:
ℎ
feat
=
𝑤
1
⋅
LN
(
ℎ
11
)
+
𝑤
2
⋅
LN
(
ℎ
23
)
+
𝑤
3
⋅
LN
(
ℎ
36
)
h
feat
	​

=w
1
	​

⋅LN(h
11
	​

)+w
2
	​

⋅LN(h
23
	​

)+w
3
	​

⋅LN(h
36
	​

)

That single blended tensor h_feat is what feeds the diacritic head.

2. ctx + changing slot and char for each character

Yes, you understood this 100%!

ctx is built once per token t:
ctx
𝑡
=
ℎ
feat
,
𝑡
−
1
+
LayerNorm
(
emb
𝑡
)
ctx
t
	​

=h
feat,t−1
	​

+LayerNorm(emb
t
	​

)
Notice why it uses 
ℎ
feat
,
𝑡
−
1
h
feat,t−1
	​

 (from the previous token) + 
emb
𝑡
emb
t
	​

 (the surface embedding of token t, with no diacritics): this gives the model all past context + the current undiacritized word, without leaking token t's own input diacritics.
Inside token t (e.g., "كتب"):
1st character (ك): ctx_t + LayerNorm(slot(0)) + LayerNorm(char('ك')) → self.head → predicts diacritic for ك.
2nd character (ت): keep the same ctx_t, just change to slot(1) and char('ت') → self.head → predicts diacritic for ت.
3rd character (ب): keep the same ctx_t, just change to slot(2) and char('ب') → self.head → predicts diacritic for ب.

And yes, during Stage 1 backprop, we update:

fda (diac, pos, char, and the mlp)
layer_weights (the 3 layer-mixing weights)
slot (the output position table)
self.head (the diacritic prediction MLP)
3. Stage 2 goal

Yes, exactly right. In Stage 1, Qwen's 36 layers are frozen and were originally trained mostly on undiacritized text. In Stage 2, QLoRA lets the 36 layers adapt their attention (and MLP projections) so the model actively uses diacritic information and produces sharper hidden states for predicting diacritics.

4. The 2 heads (lm_head vs self.head) and how generation connects them
lm_head predicts the next surface token — yes, always without diacritics, because Qwen's vocabulary only contains undiacritized surface tokens.
self.head (the diacritic head) predicts only the diacritic classes (0..16) for each Arabic letter inside a token.

During text generation (generate_diacritized), lm_head's output probabilities do not go directly into self.head. Instead, the loop works like this at each step:

lm_head picks the next surface token ID (say "الولد").
We look up "الولد"'s surface embedding emb_next.
We form ctx = h_prev + LayerNorm(emb_next) and pass it + "الولد"'s slot and char IDs into self.head to predict the diacritics for "الولد" → "الْوَلَدُ".
We encode those predicted diacritics with fda, add emb_next + fda(predicted_diacritics), and feed that into Qwen so the model sees the diacritics of the word it just generated before predicting the next word.







السلام عليكم أخي يمكنك التواصل معي لدي خبرة في جال الذكاء الإصطناعي و خبرة في وكلاء الذكاء الإصطناعي
يمكنك الإطلاع على مشاريعي و خبراتي من خلال رابط الجيتهاب : https://github.com/IyadKouloughli?tab=repositories
أو الإطلاع على بروفايلي على لينكد إين : https://www.linkedin.com/in/iyad-kouloughli-5126832b5/




from this hadith dataset i want you to create for me data to try finetune on them on stage 3 so this data be questions about hadith and answers,
so for each hadith the user can give you hadith (matn and sanad, or matn only) and ask you about the grade of the hadith, also he can ask you about the book, or about the chapter of it, also if he give you only matn he can ask you to give him the sanad.
so for  this task i want you to make for me data to finetune on it, ensure you do no wrong on this data, and for the grade, book, chapter make it arabic not english.
[train.json](file;file:///d%3A/iyad_kouloughli/iyad%20cours%20%2B%20projects/Ahadith%20paper/Arabic%20Morphology-Aware%20LLM/FDA%20%2B%20Base/hadith_data_tokenizers/hadith_data/train.json) this is important thing so ensure you do no mistake