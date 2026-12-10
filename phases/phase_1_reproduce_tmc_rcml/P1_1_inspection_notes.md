# P1.1: How TMC and RCML handle data, splits and conflict (line-level notes)

Owner: Tamim. Repos inspected at these commits:
- TMC: `Han-Zongbo/TMC` @ `a3272b8746861c76a3461943b5eee51df5b5a8fe` (folder `TMC ICLR/`)
- RCML: `jiajunsi/RCML` @ `c9c5ab41e6fe62a85e5f6441a4dc7b568e1fa421`

## TMC (ICLR 2021)

| What | Where | Finding |
|---|---|---|
| Split | `data.py:27-32` | Fixed split stored in the file `datasets/handwritten_6views.mat`: 1600 train / 400 test. No validation set. |
| Scaling | `data.py:27,31,53-56` | `MinMaxScaler.fit_transform` is called **separately on train and on test**. The test set is scaled with its own min/max, not the training statistics. |
| Model | `model.py:136-150`, `train.py:47` | `dims=[[240],...]` means each view's "MLP" is a **single linear layer + Softplus**: no hidden layer, no dropout. |
| Fusion | `model.py:60-110` | Reduced Dempster rule applied **sequentially** over views (`DS_Combin_two(alpha_a, alpha[v+1])`, line 109), so the result depends on view order. |
| Loss | `model.py:7-31,112-123` | Digamma EDL loss per view + on the fused opinion, KL annealed over `lambda_epochs=50`. |
| Training | `train.py:36-43,95-100` | 500 epochs, batch 200, Adam lr 3e-4, wd 1e-5. **No early stopping or model selection**: accuracy is from the last epoch. Unseeded. |
| Hardware | `train.py:10`, `model.py:8` | Hard-codes `CUDA_VISIBLE_DEVICES="1"` and `.cuda()`. On a single-GPU machine such as a Kaggle T4, GPU "1" does not exist, so the script fails as written. |
| Conflict / noise code | — | **The ICLR folder has no conflict or noise injection at all.** TMC's conflict numbers in the RCML paper come from RCML's protocol, not TMC's code. |

## RCML (AAAI 2024)

| What | Where | Finding |
|---|---|---|
| Scaling | `data.py:13-14,42-48` | MinMax scaling is fitted on the **whole dataset (train + test) before splitting**: a train/test leak. |
| Split | `main.py:18-21,65-68` | Random 80/20 split of all 2000 samples (1600/400). No validation set. Unseeded. |
| Model | `model.py:24-39` | Same single-linear-layer + Softplus evidence head per view (`dims=[[240],...]`). Dropout 0.1 exists only between hidden layers, so it is unused here. |
| Fusion | `model.py:17-19` | "Average" fusion is a **running pairwise average**, `e_a = (e_i + e_a)/2`. With 6 views the last view gets weight 1/2 and the first view 1/32, so it is not a true mean and depends on view order. |
| Loss | `loss_function.py:84-117` | Digamma EDL loss averaged over the fused and per-view opinions, plus the conflictive degree loss with `gamma=1`. |
| Training | `main.py:112-123` | 500 epochs, batch 200, Adam lr 3e-3, wd 1e-5, annealing 50. Last-epoch evaluation, no model selection. |
| Which experiment runs | `main.py:14,61,125` | `__main__` calls **`conflict(args)` on PIE** only. `normal()` (HandWritten) is never called by default. |
| Conflict recipe | `main.py:71` | On the test indices: Gaussian noise to 10% of samples (σ=0.5), then conflict to 40% of samples. |
| `addNoise` | `data.py:57-63` | Picks a random **number** of views `randint(V)`, which **can be 0**, so some "noisy" samples are not changed at all. Noise is added after MinMax scaling. |
| `addConflict` (= our P1) | `data.py:65-77` | The prototype for class c is the **first sample of class c in the whole dataset** (`np.where(self.Y == c)[0][0]`), which is usually a **training** sample. One random view of each selected test sample is replaced with the prototype of class `(y+1) mod K`. Every conflicting sample of the same class therefore gets the **identical** vector: an artefact, not natural conflict. |
| Overlap | `main.py:71` | Noise and conflict are drawn independently, so a sample can get both. |

## Consequences for our audit

1. Our **P1** must use the first **test** sample of class `(y+1) mod K` (leak-free counterpart), as already stated in the pipeline document. **P2** (random other-class sample) removes the identical-prototype artefact.
2. Neither repo has a validation split or early stopping. Our equal-budget arm (val_tune NLL early stopping) is a real change from the authors' setup and should be stated in the paper.
3. RCML's scaler leak and TMC's separate test scaling are both fixed in our pipeline by the train-only `StandardScaler`. The "authors' defaults" arm keeps MinMax but must fit it on train only (setup file §5).
4. Both models' fusion depends on **view order** (Dempster applied sequentially; RCML's running average). Fix the view order per dataset and record it.
5. The setup file's "B1 per-view heads" and "1–2 hidden layers" backbone differ from the authors' **zero-hidden-layer** heads. Expect the authors' defaults arm to behave differently from the Optuna arm.
