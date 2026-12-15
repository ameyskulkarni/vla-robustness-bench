# VLA Learning 3: SmolVLA

Dec 10, 2026 · @Cooldude

SmolVLA is a 450M-parameter vision-language-action model from Hugging Face. A small, **frozen** vision-language model reads the camera images, the task sentence and the robot state. A 100M-parameter **action expert** turns what it read into a chunk of 50 actions using flow matching. By default fine-tuning trains only the action expert, so the vision encoder never adapts to new views. That fact is the reason your project's Run C and the adapter idea exist.

Reading time: about 45 minutes. Read Learning 1 (chunking) and Learning 2 (flow matching) first.

## 0. Background: transformers in five minutes

Skip this section if you already know how attention works.

**Tokens.** A transformer works on a list of tokens. A token is just a vector of numbers (960 of them inside SmolVLA's language model) that stands for one piece of input: a word piece, a patch of an image, or the robot state. Everything SmolVLA sees is turned into tokens first.

**Attention.** In each layer, every token updates itself by gathering information from other tokens. To do that, each token produces three vectors:

- a **query**: what am I looking for?
- a **key**: what do I contain?
- a **value**: what do I hand over if someone attends to me?

A token compares its query with every other token's key (a dot product), turns the scores into weights that sum to 1 (softmax), and takes the weighted average of their values.

```mermaid
flowchart LR
    Q["Action token: query"] --> S["Score against each key"]
    K1["Image token 1: key, value"] --> S
    K2["Image token 2: key, value"] --> S
    K3["Text token: key, value"] --> S
    S --> W["Softmax: weights that sum to 1"]
    W --> O["Weighted average of the values"]
```

**Self-attention vs. cross-attention.** In self-attention, the queries, keys and values all come from the same list of tokens. In cross-attention, the queries come from one list (SmolVLA's action tokens) and the keys and values from another (the VLM's image, text and state tokens). Cross-attention is how one part of a model reads another part's output.

**Masks.** A mask says which tokens may look at which. A **causal** mask lets each token see only tokens before it, like reading a sentence left to right.

**Prefix and suffix.** SmolVLA splits its tokens into a **prefix** (image, text and state tokens, processed by the VLM) and a **suffix** (the 50 action tokens, processed by the action expert). The prefix's keys and values are computed once per chunk and cached, then reused by all 10 flow-matching steps (`use_cache=true`).

**Vision transformers and SigLIP.** A vision transformer cuts an image into small square patches (16 × 16 pixels here) and treats each patch as a token. SigLIP is a vision transformer trained on millions of image-caption pairs to make an image's features match its caption's. That teaches it **what** is in an image very well. It was never trained to keep **where** things are stable when the camera moves, which is one reason a camera shift can confuse a policy built on it.

## 1. The whole model on one page

```mermaid
flowchart TB
    subgraph IN["Inputs at one time step"]
        IMG1["Agentview camera image"]
        IMG2["Wrist camera image"]
        TXT["Task sentence"]
        ST["Robot state: 8 numbers"]
    end
    subgraph VLM["Vision-language model: SmolVLM-2, frozen"]
        ENC["SigLIP vision encoder"]
        PS["Pixel shuffle: 64 tokens per image"]
        TOK["Text tokenizer"]
        SP["State projection: 1 token"]
        LM["SmolLM2 language model: first 16 layers only"]
    end
    subgraph EXP["Action expert: about 100M, trained"]
        AE["Cross-attention + self-attention layers"]
    end
    IMG1 --> ENC
    IMG2 --> ENC
    ENC --> PS --> LM
    TXT --> TOK --> LM
    ST --> SP --> LM
    LM -- "features (keys and values)" --> AE
    NOISE["Noisy action chunk + time t"] --> AE
    AE --> VEL["Velocity"]
    VEL --> LOOP["10 flow steps"]
    LOOP --> OUT["Chunk of 50 actions"]
```

Read it in two halves. The top half **understands** the scene and the instruction once per chunk. The bottom half **generates** the actions, running 10 times per chunk as in Learning 2.

## 2. Each part in plain words

| Part | What it does | Key numbers | Trained by default? |
| --- | --- | --- | --- |
| SigLIP vision encoder | Turns each image into a grid of feature vectors | Images resized (with padding) to 512 × 512 | No |
| Pixel shuffle | Merges neighbouring patches so each image becomes few tokens | 64 tokens per image | No |
| Text tokenizer | Splits the task sentence into tokens | Up to 48 tokens | No |
| State projection | One linear layer that turns the robot state into a token | 1 token | Yes, in the original recipe |
| SmolLM2 language model | Mixes image, text and state tokens so each knows about the others | Only the first 16 layers are used | No |
| Action expert | Predicts the flow-matching velocity for the action chunk | About 100M parameters, width 0.75× the VLM's | Yes |

The whole model is about 450M parameters, roughly 15 times smaller than OpenVLA (7B) and 7 times smaller than π0 (3.3B).

### One forward pass, with tensor shapes

Follow one LIBERO training sample through the model. B is the batch size. Widths are for the SmolVLM2-500M backbone that `smolvla_base` uses; if a LeRobot update changes them, print `model.config` to check.

| Step | What happens | Shape |
| --- | --- | --- |
| Agentview image from the dataset | `observation.images.image`, values 0–1 | B × 3 × 256 × 256 |
| Resize with padding | Scaled up to 512 × 512 keeping aspect ratio, then scaled to −1…1 for SigLIP | B × 3 × 512 × 512 |
| SigLIP encoder | 512 ÷ 16 = 32 patches per side, 32 × 32 = 1,024 patch tokens | B × 1024 × 768 |
| Pixel shuffle | Each 4 × 4 block of neighbouring tokens is merged into one wider token | B × 64 × 12288 |
| Connector | A linear layer maps each token to the language model's width | B × 64 × 960 |
| Wrist image | Same path | B × 64 × 960 |
| Task sentence | Tokenized, up to 48 tokens | B × ≤48 × 960 |
| Robot state | 8 numbers, normalized, zero-padded to 32, one linear layer | B × 1 × 960 |
| Prefix | Everything above, joined | B × about 177 × 960 |
| Language model | First 16 layers; their keys and values are cached | B × about 177 × 960 |
| Noisy action chunk | 50 actions, each normalized and zero-padded from 7 to 32 numbers | B × 50 × 32 |
| Into the expert | Linear projection plus the time embedding | B × 50 × 720 |
| Expert output | Velocity, projected back to 32 numbers per action | B × 50 × 32 |
| Final actions | After 10 flow steps, keep the first 7 numbers, un-normalize | B × 50 × 7 |

Two things to take from this table. First, the camera image is squeezed from 1,024 patch tokens into 64, so fine spatial detail is compressed early. Second, states and actions are padded to 32 numbers so one pretrained model can serve robots with different numbers of joints.

## 3. Three tricks that keep it small and fast

1. **Few visual tokens.** Large VLMs cut an image into many tiles and hundreds of tokens. SmolVLA uses one global 512 × 512 image and compresses it to 64 tokens. Fewer tokens means much less compute in every layer.
2. **Layer skipping.** Features from the middle of a language model are often as useful for control as the final ones. SmolVLA keeps only the first half of the layers. In the paper's ablation, using 16 layers scored 78.5% on LIBERO and all 32 scored 80.3%: half the compute for under 2 points.
3. **A slimmer action expert.** The expert's hidden size is 0.75× the VLM's.

The result trains about 40% faster than π0 with about 6× less memory, which is why it fits your 24 GB GPU.

## 4. Inside the action expert

The expert is a small transformer whose inputs are the 50 noisy action tokens. Its layers alternate between two kinds of attention:

```mermaid
flowchart LR
    A["Noisy action tokens"] --> CA1["Cross-attention: look at the VLM features"]
    CA1 --> SA1["Self-attention: actions look at earlier actions"]
    SA1 --> CA2["Cross-attention"]
    CA2 --> SA2["Self-attention"]
    SA2 --> MORE["... repeat ..."]
    MORE --> V["Velocity for each of the 50 actions"]
```

- **Cross-attention** asks "what in the scene matters for this action?" It pulls information from the image, text and state features.
- **Self-attention** asks "does this action fit the ones before it?" It is **causal**: action 20 can look at actions 1–19 but not 21–50, which keeps the chunk smooth.

The paper's ablations back each choice (LIBERO success, expert trained from scratch):

| Design | Success |
| --- | --- |
| Cross-attention only | 79.0% |
| Self-attention only | 74.5% |
| Interleaved, as used | 85.5% |
| Causal self-attention | 74.5% |
| Bidirectional self-attention | 67.5% |

## 5. How it was pretrained, and how well it works

Pretraining used **481 community datasets** from the Hugging Face Hub: about 22.9K episodes and 10.6M frames, mostly cheap SO-100 arms recorded by hobbyists. Messy task labels were cleaned with a VLM, and camera views were renamed to a standard order (top, wrist, side). Only the action expert was trained; the VLM stayed frozen.

LIBERO success after fine-tuning:

| Model | Size | Spatial | Object | Goal | Long | Average |
| --- | --- | --- | --- | --- | --- | --- |
| OpenVLA | 7B | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| π0 | 3.3B | 90 | 86 | 95 | 73 | 86.0 |
| SmolVLA | 0.45B | 90 | 96 | 92 | 71 | 87.3 |

On real SO-100 tasks it averaged 78.3%, against 61.7% for π0 and 48.3% for ACT. Without community pretraining it fell to 51.7%, so pretraining matters.

**Asynchronous inference** (real robots only): the robot keeps executing the current chunk while the server already computes the next one. Tasks finished in 9.7 s instead of 13.75 s. In simulation you won't use it.

## 6. What's frozen when you fine-tune in LeRobot

These config fields decide what learns. Their defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `freeze_vision_encoder` | `true` | SigLIP weights don't change |
| `train_expert_only` | `true` | The whole VLM (encoder and language layers) is frozen; only the expert learns |
| `chunk_size` | 50 | Actions predicted per call |
| `n_action_steps` | 50 | Actions executed per call: fully open loop. Set it yourself (see Learning 1) |
| `num_steps` | 10 | Flow-matching steps at inference |
| `num_vlm_layers` | 16 | Layers kept by layer skipping |

Two practical warnings:

- For **Run C**, setting `freeze_vision_encoder=false` alone may do nothing while `train_expert_only=true` keeps the whole VLM frozen. Check the code path, and before every run print the number of trainable parameters. If Run C shows the same count as Run B, the encoder isn't training.
- Unfreezing the encoder with full fine-tuning needs fp32 master weights (see the precision row in your plan) and a lower learning rate for the encoder, or it can forget what it learned in pretraining.

### The fine-tuning recipe

These are SmolVLA's default training settings in LeRobot. Keep them identical across all your runs.

| Setting | Default |
| --- | --- |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 1e-10 |
| Learning rate | 1e-4 peak, 100 warmup steps, cosine decay to 2.5e-6 |
| Gradient clipping | Norm 10 |
| State and action normalization | Mean and standard deviation from the dataset's `meta/stats` |
| Image normalization | None from stats; pixels are rescaled to −1…1 inside the model |

**How long to train.** Epochs ≈ steps × batch size ÷ frames in the dataset. Read the frame count for your Spatial subset from the dataset's `meta/info.json` (or count rows after filtering), and aim for the 5–10 epochs LeRobot recommends. Then use the speed you measure on Evening 0 to check the run fits overnight.

**LIBERO-specific details** that cause silent bugs:

- **Camera keys.** `observation.images.image` is the agentview camera, `observation.images.image2` the wrist camera. Your augmentation and view dropout must touch only the first.
- **Flipped images.** LIBERO renders images upside down. LeRobot's LIBERO dataset and environment already rotate them by 180°. If you write your own evaluation loop, apply the same rotation (`img[::-1, ::-1]`), or the policy sees every scene upside down and fails everywhere.
- **Gripper sign.** The last action number is the gripper: −1 opens, +1 closes in LIBERO.

### Where to change the code

File and function names move between LeRobot versions, so search for them rather than trusting a path.

- **Augmentation (Run B).** LeRobot applies `image_transforms` when the dataset returns a frame (see `lerobot/datasets/transforms.py`). Its built-in transforms apply the same jitter to every camera, so for agentview-only geometric transforms and view dropout, wrap the dataset: take the frame dict, change `observation.images.image`, return it.
- **Unfreezing (Run C).** Look for where `freeze_vision_encoder` and `train_expert_only` are read in the SmolVLA model code (a function that sets `requires_grad`). Then confirm with a parameter count:

```python
n = sum(p.numel() for p in policy.parameters() if p.requires_grad)
print(f"trainable parameters: {n / 1e6:.1f}M")
```

- **Feature adapter (Run E).** Find the function that embeds images (search the smolvla folder for `embed_image`). Its output is the 64 visual tokens per image after the connector. Apply a learned scale and shift there:

```python
class FTM(torch.nn.Module):
    def __init__(self, dim=960):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.ones(dim))   # starts as "no change"
        self.beta = torch.nn.Parameter(torch.zeros(dim))

    def forward(self, tokens):          # tokens: B x 64 x dim
        return tokens * self.gamma + self.beta
```

With a width of 960 that is 1,920 trainable parameters. Starting at γ = 1 and β = 0 means the model begins exactly as the pretrained one and only learns a correction.

## 7. Where your project touches the model

```mermaid
flowchart LR
    IMG["Camera image"] --> AUG["Run B: augmentation changes the image"]
    AUG --> ENC["SigLIP encoder"]
    ENC --> FTM["Run E: tiny scale-and-shift adapter"]
    FTM --> LM["Language model layers"]
    LM --> AE["Action expert: trained in every run"]
    C["Run C: unfreeze the encoder"] -.-> ENC
```

- **Run B** changes only what the images look like. The frozen encoder still produces its fixed features; only the action expert learns to cope with them.
- **Run C** lets the encoder itself adapt to shifted views.
- **Run E** (stretch goal) keeps the encoder frozen but learns a per-channel scale and shift on its output, a few thousand parameters. The [paper behind it](https://arxiv.org/abs/2512.02902) found this recovered most of the viewpoint drop on π0.5, which also uses SigLIP.

The central question your runs answer: is the camera-shift problem in the features, or in how the action head uses them?

## Check yourself

- 1\. Name the two halves of SmolVLA and how often each runs per action chunk.

  The VLM (encoder + language layers) runs once per chunk to understand the scene. The action expert runs 10 times per chunk, once per flow-matching step.
- 2\. Why can't data augmentation alone change what the vision encoder sees?

  The encoder's weights are frozen by default. Augmentation changes its inputs, but only the action expert learns from them.
- 3\. You launch Run C and the trainable parameter count matches Run B. What's wrong?

  The encoder is still frozen, most likely because `train_expert_only` is still true.
- 4\. What does a causal mask in the expert's self-attention do?

  Each action can attend only to earlier actions in the chunk, not later ones.

## Sources

- [SmolVLA paper](https://arxiv.org/abs/2506.01844) (Shukor et al., 2025): architecture, ablations, results
- [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla)
- [A SmolVLA config.json on the Hub](https://huggingface.co/continuallearning/smolvla_image_only_lsy_stack/blob/main/config.json), for the default field values
- [VLA Models Are More Generalizable Than You Think](https://arxiv.org/abs/2512.02902): the feature-adapter idea
