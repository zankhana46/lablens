# Fine-tuning

One QLoRA adapter per task (Task A: molecule image to SMILES; Task B: dose-response plot QA), trained in parallel,
one per T4 on Kaggle. Design choices and the reason for each are in the docstring of `train_qlora.py`.

| File | Job |
|---|---|
| `train_qlora.py` | train one adapter: 4-bit language model, fp16 vision tower, LoRA rank 16 on the language layers, answer-only loss, resumable, optional private Hub checkpoints |
| `pack_train.py` | zip the DATA: first 8,000 training examples per task (nested prefixes), the validation head and the images |
| `make pack-code` | zip the two scripts Kaggle runs (`train_qlora.py`, `infer.py`); small, so a code fix is a quick re-upload |

## Stages (nothing big runs blind)

0. **Timing test** (about 15 minutes): 30 optimizer steps per task. Reports seconds per example, peak GPU memory,
   and whether the loss falls without NaNs. It also checks that bitsandbytes works on Kaggle's CUDA.
1. **Pilot** (about 1,000 examples per task): whole pipeline once, including evaluation and the regression gate.
2. **Main run**, sized from the measured speed. Anything over about an hour needs a decision first.

## Running on Kaggle

1. Locally: `make pack-train` and upload `build/train_pack.zip` as a **private** Kaggle dataset `lablens-train` (once);
   `make pack-code` and upload `build/code_pack.zip` as a private dataset `lablens-code` (new version after every code change).
2. New notebook: accelerator GPU T4 x2, internet on, dataset attached. Install the pinned libraries:
   `pip install -q transformers==5.24.1 accelerate==1.16.0 peft==0.21.2 bitsandbytes==0.50.2`.
   Then `pip uninstall -y torchao`: Kaggle ships torchao 0.10, peft rejects anything below 0.16 as soon as it
   adapts an ordinary (non-4-bit) layer, so evaluating an adapter fails with an ImportError. We do not use torchao.
3. Launch one process per GPU, each seeing only its own GPU (`CUDA_VISIBLE_DEVICES`), with `subprocess.Popen`
   (Kaggle does not allow `!cmd &`). The commands are in the Stage 0 instructions in the project chat; a `--max-steps`
   run is the timing test, a run without it trains for `--epochs` (default 1).
4. Rerunning the same command resumes from the last checkpoint (local, or the Hub repo given by `--hub-repo`).
5. Hub checkpoints need a Hugging Face write token stored as a **Kaggle Secret** named `HF_TOKEN` and exported into
   the environment in the notebook. Never put a token in code, a notebook cell that is saved, or a file.

Training uses the same prompts and image limits as `eval/infer.py`, so training and evaluation see the same inputs.
