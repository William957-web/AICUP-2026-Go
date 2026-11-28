# AI CUP 2026 圍棋棋力預測（競賽二）

給一位玩家的 5／10／15／20 盤棋，預測他的段級位（D、C、B、A、1D–6D）。
最終提交在 800 題上融合三種證據：

1. **HumanSL 棋力打分**（`dense/`）：用 KataGo 的人類風格網路給雙方每一手打分，再以 LDA＋logistic 預測段位。
2. **對手身份通道**（`identity/`）：14 個 Transformer 辨識模型認出每盤棋的對手，再以最大概似讀出
   （`mlread.py`）學「認出對手 k → 對面是哪一級」。
3. **反查**：找出題目本人以「對手」身分出現的訓練棋局，由梯度提升驗證器判斷真假，取該局擁有者的段位當證據。

再加上棋風傾斜與先驗偏移，最後依官方計分取期望分數最高的段位（`identity/ml_submit.py`）。

## 環境

- Python 3.13 以上（最終一步用 Python 3.14.8），套件見 `requirements.txt`。
- GPU 階段：CUDA GPU（訓練用 A100 與 RTX 4090；重新推論用 L4 24 GB 即可）。
- HumanSL 掃描：KataGo v1.18.2 與網路 `b18c384nbt-humanv0`，由 `dense/dense_scan_remote_v2.py` 依 sha256 自動下載。
- C 編譯器（`identity/goseq.c` 第一次使用時會自動用 gcc 編譯）。

```bash
pip install -r requirements.txt
```

## 資料與權重

程式碼不含資料。下列檔案都放在本資料夾（`chal1/`）底下，也可以用環境變數 `CHAL1_ROOT` 指到別處：

- `tests/`：官方測試題（`rank_prediction_test_public.csv`、`rank_prediction_test_private.csv`、`sample_submission_rank.csv`），請由競賽頁面取得。
- `artifacts/20261111-humansl-full-budget/source/`：官方訓練資料 `aicup2026_go_training_v1.1.tar.xz` 及解開後的 `training/train_<段位>.csv`，只有從頭重跑時需要。`bash scripts/fetch_official_data.sh` 會從主辦單位的 GitHub Releases（https://github.com/AILAB-NDHU/aicup2026-go-dataset）下載並核對 sha256。
- 權重與中間檔：下載 `chal1_v9k_artifacts.zip`（Google Drive：https://drive.google.com/file/d/1jqU4JPUOBoXFVR3Zvqvbd5-3TKdXUKlD/view?usp=sharing，4.95 GB，zip 的 sha256 為 `4aa0a3fee8fe3d99c7bbd60ec70d358a81becad84382e54496c4c89e2149247f`），把解開後 `chal1_v9k_artifacts/` 裡的 `artifacts/`、`submission/` 放進 `chal1/`。共 288 個檔案，放置位置與 sha256 列在 `ARTIFACTS.sha256`，可用 `sha256sum -c ARTIFACTS.sha256` 核對。內容包括：
  - 15 個辨識模型的權重與類別表（4.4 GB）；
  - 最後一步的輸入（1.0 GB）；
  - 讀出參數；
  - HumanSL 掃描結果（0.4 GB）；
  - 資料準備用的切分清單與官方題、校準題的棋局表（`aux.npz`）；
  - 最終提交檔。

## 只重現最終提交檔（CPU，幾分鐘）

放好官方測試題與權重、中間檔後：

```bash
bash scripts/rebuild_submission.sh
# -> artifacts/20261117-direct/v9k_submission.csv，sha256 33d7c4cfc3ff845c882ecc6142af1dd66733dc47709129b7aa12a4645f989a33
```

## 從頭重跑

| 階段 | 指令 | 主要輸出 |
|---|---|---|
| 0. 資料準備 | `bash scripts/prepare_data.sh` | 官方題與校準玩家的棋局清單、`artifacts/20261112-identity/data/{aux,moves_train,moves_eval}.npz`、`lastown.npz` |
| 1. HumanSL 掃描（GPU） | `python3 dense/dense_run.py ...`（Colab；見 `dense/dense_run.py` 檔頭）或在 GPU 機器上直接跑 `dense/dense_scan_remote_v2.py` | `artifacts/20261111-dense/<cohort20,calib0-3,official>/part_*.npz` |
| 1b. 基準 `v3` | `python3 dense/v3_build.py artifacts/20261111-dense/submissions/v3` | `v3_probabilities.csv` |
| 2. 辨識模型訓練（GPU） | `bash scripts/train_identifiers.sh` | `model_<tag>.pt`、`ev_<tag>.npz`、`bank_<tag>.npz`、交叉驗證題快取與分折 |
| 3. 推論（GPU） | 把 `identity/` 的程式、`data/`、`models/`、`emb/`（`lastown.npz`、`fold*.npy`、`classes_*.npy`、`qcache_r2k2.npz`）放進工作資料夾後，依序執行 `WORK=<資料夾> bash identity/remote/refit_v9k.sh` 與 `refit_v9k_rev.sh` | 讀出 `terms_ml_*.npz`、`mlstate_*.pt`、反查 `matches_*`、驗證器特徵 `rev_feats_*`、`sp2_feats_*`、`ev_/bank_` |
| 4. 融合（CPU） | `bash scripts/rebuild_submission.sh` | 驗證器、棋風傾斜、先驗偏移、`v9k_submission.csv` |

## 主要模組

| 檔案 | 輸入 → 輸出 |
|---|---|
| `identity/goseq.c`、`goseq.py` | 棋譜 → 每手特徵（落點、3×3 與半徑 2 棋形、氣、提子、與前手的相對位置） |
| `identity/seq_id.py`、`seq_id2.py`、`seq_id3.py` | 每手特徵 → 玩家辨識 Transformer（`--board` 戰術代碼、`--mask-prob` 遮手輔助損失、`--splice` 拼接增強、`--held` 保留玩家） |
| `identity/ngram_id.py` | n-gram 詞袋辨識模型（CPU） |
| `identity/remote/emb_all_gpu.py` | 舊格式模型 → 對手側向量 |
| `identity/mlread.py` | 各模型向量 → 最大概似讀出：每盤的段位似然比 `terms_ml_*.npz` |
| `identity/rev_cv4.py`、`rev_official2.py` | 題目本人的向量 vs 全部訓練棋局對手側 → 反查候選 |
| `identity/rev_feats.py`、`sp_feats2.py` | 候選 → 不看標籤的特徵、稀疏 tf-idf 比對特徵 |
| `identity/rev_verify.py`、`rev_verify_official.py` | 特徵 → 驗證器 logit（HistGradientBoosting） |
| `identity/style_tilt.py`、`prior_shift.py` | 棋風傾斜、官方題段位分布估計 |
| `identity/ml_submit.py` | 全部證據 → 提交檔與機率表 |
| `identity/fuse_cv.py`、`final_cv.py`、`v9i_cv.py`、`prior_size2.py`、`fold_cv.py` | 選超參數用的交叉驗證（玩家隔離、官方條件五折） |
| `identity/repro_compare.py` | 比對重算檔與原檔（npz 逐陣列、其他逐位元組） |

## 重現性說明

- GPU 訓練不會逐位元組重現，因此提供最終提交實際使用的權重。
- 由權重重新推論（階段 3）的結果與原始中間檔只差浮點誤差：讀出驗證損失差 < 3×10⁻⁴。
- CPU 階段（4）完全確定：在三種環境上都得到逐位元組相同的提交檔（Python 3.14.8／numpy 2.5.5、Python 3.13.3／numpy 2.2.6 等）。
- 在大小核混合的 CPU 上，驗證器預設的執行緒數會讓它慢上百倍：Intel Core Ultra 7 255H 用 16 條執行緒要 48 分鐘，`OMP_NUM_THREADS=6` 只要 30 秒。這種 CPU 請把 `OMP_NUM_THREADS` 設成效能核數。
