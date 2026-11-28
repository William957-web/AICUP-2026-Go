# 外部資源

本資料夾列出兩項競賽使用的外部程式、模型與資料。這些檔案都不放在 git 裡：有的由程式自動下載並以 sha256 核對，有的收在各題的權重壓縮檔，有的只附下載程式。

官方訓練資料與測試題由主辦單位提供，不在本表中；本 repo 的程式碼不含官方資料，權重壓縮檔內含部分由官方資料整理出的檔案，說明見最上層 README。

## 競賽二（`chal1/`）

| 資源 | 版本與來源 | sha256 | 授權 | 取得方式 | 用途 |
|---|---|---|---|---|---|
| KataGo 引擎 | v1.18.2（CUDA 12.8、cuDNN 9.8.0、Linux x64），https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.8-cudnn9.8.0-linux-x64.zip | `2cb197fc9bc2050f29112abb5b83cdbad63936cb4605d6e199772aedc9806c02` | MIT | `chal1/dense/dense_scan_remote_v2.py` 自動下載並核對 | 執行人類風格網路，計算每一手的落子機率 |
| KataGo 人類風格網路 | `b18c384nbt-humanv0`，https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.bin.gz | `637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5` | KataGo Neural Network License | 同上 | 權重未修改；在 `rank_11k`、`rank_1d`、`rank_6d` 三個設定下為雙方每一手打分 |

## 競賽一（`chal2/`）

| 資源 | 版本與來源 | sha256 | 授權 | 取得方式 | 用途 |
|---|---|---|---|---|---|
| KataGo 原始碼 | commit `5246793f77b480dee91a3b92902d1a9b92860bd0`，https://github.com/lightvector/KataGo | — | MIT | 快照收在 `chal2_k13_artifacts.zip` 的 `official_main/` | 計算網路的輸入特徵與載入網路 |
| KataGo 公開網路 | `kata1-tf2-b10c384-s2941M-d5872M`，https://media.katagotraining.org/uploaded/networks/zips/kata1/kata1-tf2-b10c384-s2941M-d5872M.zip（`models/main.ckpt` 是由此壓縮檔取出的檢查點） | `1568293a552837ce173de9bf99bb1b29892049755c88dedf87b63f070bd249e3`（`models/main.ckpt`） | KataGo Neural Network License | 收在 `chal2_k13_artifacts.zip` | 權重未修改；計算取樣局面的特徵 |
| SE∞ 圍棋網路 | 權重下載自 https://rlg.iis.sinica.edu.tw/papers/strength-estimator/assets/models/go.tar.gz（壓縮檔 sha256 `885bea594a62956958de526f6a2073f48ecd181535b4d9e72d2c71a339172caf`）；程式與授權見 https://github.com/rlglab/strength-estimator | `bd57272a7b88009613eeb298661ef9216082ee5f6af5e5371021755e007ecb5c`（`chal2/models/se_infty_go.pt`） | GPL-3.0 | 收在 `chal2_k13_artifacts.zip` | 權重未修改；第一版題池的局面特徵 |
| 野狐圍棋棋譜 | https://github.com/featurecat/go-dataset | — | GPL-3.0 | 不附資料；由 `chal2/chal2/external/fox_fetch_scan.sh` 下載，`fox_to_npz.py` 轉檔 | 混合編碼器第一階段的預訓練 |

## 授權說明

- **KataGo 引擎與原始碼**：MIT 授權，見 https://github.com/lightvector/KataGo 的 LICENSE。
- **KataGo 網路**：適用 KataGo Neural Network License（https://katagotraining.org/network_license/），條文採用 MIT 授權的文字，授權對象為網路權重檔。依該頁說明，這份授權涵蓋 kata1 訓練產生的網路（少數例外，例如 g170 的網路採 CC0），也涵蓋 extra networks 中標示為 KataGo 的網路，例如 KataGo Human SL Network。
- **SE∞**：GPL-3.0。對應論文為 Chen, C.-J., Shih, C.-C., & Wu, T.-R. (2025). Strength estimation and human-like strength adjustment in games. *International Conference on Learning Representations (ICLR 2025)*。
- **野狐棋譜**：GPL-3.0，依 GitHub 頁面標示。預訓練時帳號以雜湊值儲存，不保留名稱。
