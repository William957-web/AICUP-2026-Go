# AI CUP 2026 圍棋：從棋譜集辨識玩家（競賽一）

給同一位玩家下的幾盤棋，從候選池中找出這位玩家，輸出前五名。最終提交檔共 1,600 列，由兩部分組成：

1. **第一版題池**（Public／Private 各 400 題，每位候選人 100 盤參考棋）：棋風統計、線性分類器、局部棋形、凍結的預訓練網路特徵四個分支，
   固定權重融合後做每個題池內的一對一配對（`chal2/assignment_model.py`）。這 800 列自 2026-11-04 起沒有變動。
2. **第二版題池**（Public／Private 各 400 題，600 位候選人各 10 盤參考棋，每題 1／2／3／5 盤）：13 個專家各自對
   「題目 × 候選人」打分，以線性閘門相加，再依題池結構解碼（`work/clean_stack.py`）：
   - 九個序列編碼器：Transformer 讀整盤棋的落子序列，輸出代表玩家的向量（`chal2/player_v2_seq_train.py`、`chal2/player_v2_famb_train.py`）；
   - 三個 KataGo 混合編碼器 `R384_96`、`R512_96`、`R384_48`：在序列編碼器中加入 KataGo 公開網路對局面的特徵
     （`chal2/player_v2_transformer_famb_hybrid.py`、`work/rebuild96_train.py`）；
   - 段位證據 `idrankh`：以棋力預測任務訓練的辨識模型辨識每盤棋的對手，推估題目與候選人是否同段位（`work/idrank_channel.py`）。

## 環境

- Python 3.13；套件見 `requirements.txt`。CPU 階段實測的版本為 numpy 2.2.6、scipy 1.14.1、torch 2.12.1。
- GPU 階段：Colab A100（torch 2.14.1+cu130）。重新推論在 A100 上約 61 分鐘；L4 也能執行，但較慢。
- C／C++ 編譯器（gcc、g++）：`chal2/famb/goseq.c` 與 KataGo 特徵函式庫在第一次使用時編譯。

```bash
pip install -r requirements.txt
```

## 資料與權重

程式碼不含資料。下列檔案都放在本資料夾（`chal2/`）底下（也可以用環境變數 `CHAL2_ROOT` 指到別處，工作目錄 `work/` 可用 `CHAL2_WORK`、輸出 `out/` 可用 `CHAL2_OUT`）：

- 官方檔案（不隨附）：
  - `data/official_tests.zip`：第二版測試檔 `aicup2026_player_identification_v2_tests_20261108_fix_readme.zip`；
  - `aicup2026_player_identification_tests_20261030.zip`：第一版測試檔；
  - 官方訓練資料 `train_*.csv`（只有重新解析棋譜或重新訓練時需要）。
- 權重與中間檔：下載 `chal2_k13_artifacts.zip`（Google Drive：https://drive.google.com/file/d/1DB-9Uwu6QTjse4f0bI8xnzGffnx7wgdw/view?usp=sharing ，8.31 GB，sha256 `50f8c2bbc9ebd6ede3b439f6542edcee15e38b25592a92b3308f6d0afba39f47`），把解開後 `chal2_k13_artifacts/` 裡的所有內容放進 `chal2/`，同名資料夾（`chal2/`、`work/`）與現有的合併。共 1,580 個檔案，放置位置與 sha256 列在 `ARTIFACTS.sha256`，可用 `sha256sum -c ARTIFACTS.sha256` 核對。內容包括：
  - 第二版題池的 12 個編碼器權重（`work/models/`、`work/seq/`）、兩個辨識模型與讀出表（`work/chal1id/`）；
  - 這些模型在驗證玩家與官方題池上的向量、分數矩陣與段位證據（`work/`）；
  - 解析後的棋譜（`data/dev.npz`、`chal2/artifacts/v2-20261111/seq-data/`）、驗證題目清單、玩家切分清單；
  - KataGo 公開網路 `models/main.ckpt` 與原始碼快照 `official_main/`；
  - 三個混合編碼器前三段訓練的權重與紀錄（`lineage/`）；
  - 第一版題池的四分支分數、模型與中間檔（`chal2/artifacts/`）、預訓練網路 `chal2/models/se_infty_go.pt`；
  - 最終提交檔（`submission/`）與 A100 上該次執行的輸出（`out/run1/`）。

## 只重現最終提交檔（CPU，約半分鐘）

放好權重、中間檔與兩個官方測試檔後：

```bash
bash scripts/rebuild_submission.sh
# -> out/rebuild/submission_clean_K13.csv，sha256 c37e48447e139356a7d56d3eb49e9c3254edd3c9aa24b52e29d0ec532e73e06a
```

腳本重新擬合閘門、對兩個官方題池打分與解碼，並重跑第一版題池的配對，確認其 800 列與提交檔相同。

## 從頭重跑

| 階段 | 指令 | 主要輸出 |
|---|---|---|
| 0. 資料準備（CPU） | `TRAIN_DIR=<train_*.csv 目錄> bash scripts/prepare_data.sh` | `chal2/artifacts/v2-20261111/seq-data/{train,dev,pools}.npz`、驗證題目清單 |
| 1. 序列編碼器訓練（GPU） | `bash scripts/train_sequence_encoders.sh` | 九個 `best.pt` |
| 2. 混合編碼器訓練（GPU） | `bash scripts/train_hybrids.sh 0`…`4`（列出各階段指令） | `lineage/` 各階段權重、`work/models/R*/final.pt` |
| 3. 辨識模型（GPU） | `bash scripts/train_rank_identifiers.sh` | `work/chal1id/model_seqa*.pt`、`ev_*`、`bank_*` |
| 4. 第一版題池（CPU，特徵抽取需 GPU） | `bash scripts/train_old_pools.sh` | `chal2/artifacts/ensemble/` |
| 5. 設定選擇（CPU） | `bash scripts/select_config.sh` | 各設定的交叉驗證分數 |
| 6. 推論（GPU） | `bash scripts/run_inference.sh` | 向量、分數矩陣、`out/run1/submission_clean_K13.csv` |
| 7. 融合（CPU） | `bash scripts/rebuild_submission.sh` | `out/rebuild/submission_clean_K13.csv` |

## 主要模組

| 檔案 | 輸入 → 輸出 |
|---|---|
| `chal2/player_v2_seq_data.py` | 官方訓練 CSV、測試檔 → 落子序列陣列（訓練、驗證玩家、題池） |
| `chal2/rebuild_benchmark_pools.py` | 官方訓練 CSV、來源清單 `benchmark-disjoint/manifest.json` → 本地驗證題池的四個 CSV。這四個檔已隨權重檔提供，此程式可由官方檔重建並核對 sha256（選用） |
| `chal2/player_v2_seq_train.py` | 落子序列 → 整盤序列編碼器（`x*`）；內含驗證題池的抽樣 `make_pools` 與官方計分 |
| `chal2/player_v2_famb_train.py`、`chal2/famb/goseq.c` | 目標玩家每一手的特徵（落點、棋形、氣、提子、相對位置）→ 單方序列編碼器（`fb*`、預訓練與微調） |
| `chal2/player_v2_legacy_sequence_embed.py` | 序列編碼器權重、棋譜 → 每盤棋的向量 |
| `build_native_katago_inputs.py`、`native_katago_inputs.cpp`、`extract_native_main_views.py` | 棋譜、KataGo 網路 → 每盤最多 96 個局面的 1,155 維特徵 |
| `chal2/player_v2_transformer_famb_hybrid.py`、`chal2/hybrid/hybrid_full_train.py`、`work/rebuild96_train.py` | 序列編碼器＋KataGo 特徵 → 混合編碼器的訓練與向量輸出 |
| `work/idrank_channel.py`、`work/chal1id/idread.py` | 對手側的辨識結果 → 題目與候選人同段位的對數貝氏因子 |
| `chal2/review/evaluate_paired_sequence_objectives.py` | 向量 → 分數矩陣（同色原型、題池內的分類頭、樞紐修正） |
| `chal2/review/conditional_fusion.py`、`chal2/review/evaluate_decision_recovery.py` | 各專家的分數矩陣 → 閘門權重（玩家分組的交叉驗證） |
| `chal2/player_v2_seq_decode.py` | 融合分數 → 依題池結構解碼後的分數 |
| `work/clean_stack.py` | 設定選擇（`study`）、分數矩陣（`branches`、`official`）、融合與提交檔（`final`） |
| `work/clean_pipeline.sh` | 第二版題池的完整推論流程 |
| `chal2/style_*.py`、`linear_style*.py`、`local_patterns.py`、`pattern_infer.py`、`extract_se.py`、`neural_*.py`、`ensemble.py`、`assignment_model.py` | 第一版題池的四個分支、融合與一對一配對 |
| `chal2/external/` | 野狐公開棋譜的下載、轉檔，與官方訓練集合併（僅用於預訓練） |
| `chal1_identity/seq_id.py` | 棋力預測任務的辨識模型（`seqa`、`seqa3`）訓練程式；三個檔案與 `../chal1/identity/` 的同名檔相同，只在階段 3 使用 |

## 重現性說明

- GPU 訓練不會逐位元重現，因此提供最終提交實際使用的權重，以及各階段的訓練紀錄。
- 由權重重新推論（階段 6）：在 Colab A100 上四次執行得到逐位元相同的提交檔；在 L4 上，向量與 A100 的餘弦相似度約 0.99999，
  800 列中有 18 列第 2–5 名的順序不同，第一名全部相同。
- CPU 階段（7）在 Colab 與本機（Python 3.13.3、torch 2.12.1、numpy 2.2.6）得到逐位元相同的提交檔。在本機由向量重新計算官方題池的分數矩陣時，
  矩陣與 Colab 的結果有浮點差異（最大 1.6×10⁻⁴），提交檔仍然相同。
- 資料準備（階段 0）在本機重新執行後，`train.npz`、`dev.npz`、`pools.npz` 的 sha256 與原檔相同，八份驗證題目清單也相同。
- 發布的程式與實際執行的版本只差路徑設定：原程式寫死 Colab 上的路徑，這裡改為相對於本資料夾並可用環境變數覆寫。
