# AI CUP 2026 圍棋棋力與風格預測競賽（TEAM_11347/TEAM_11348）

本 repo 收錄兩項競賽最終提交的程式。各資料夾是獨立的專案根目錄，環境、資料放置與重現步驟寫在各自的 README.md。

| 資料夾 | 內容 |
|---|---|
| `chal1/` | 競賽二：從圍棋棋譜預測玩家棋力等級（最終提交 `v9k`） |
| `chal2/` | 競賽一：從圍棋棋譜集辨識玩家（最終提交 clean K13） |
| `out_source/` | 兩項競賽使用的外部程式、模型與資料：來源、版本、sha256、授權與取得方式 |

## 權重與中間檔

權重和中間檔太大，不放在 git 裡，請由下列連結下載，解開後放進對應的資料夾。

| 競賽 | 檔案 | 下載 | zip 的 sha256 |
|---|---|---|---|
| 競賽二（`chal1/`） | `chal1_v9k_artifacts.zip`（4.95 GB） | [Google Drive](https://drive.google.com/file/d/1jqU4JPUOBoXFVR3Zvqvbd5-3TKdXUKlD/view?usp=sharing) | `4aa0a3fee8fe3d99c7bbd60ec70d358a81becad84382e54496c4c89e2149247f` |
| 競賽一（`chal2/`） | `chal2_k13_artifacts.zip`（8.31 GB） | [Google Drive](https://drive.google.com/file/d/1DB-9Uwu6QTjse4f0bI8xnzGffnx7wgdw/view?usp=sharing) | `50f8c2bbc9ebd6ede3b439f6542edcee15e38b25592a92b3308f6d0afba39f47` |

## 重現最終提交

| 競賽 | 指令（在該資料夾內執行） | 最終提交檔的 sha256 |
|---|---|---|
| 競賽二 | `bash scripts/rebuild_submission.sh` | `33d7c4cfc3ff845c882ecc6142af1dd66733dc47709129b7aa12a4645f989a33` |
| 競賽一 | `bash scripts/rebuild_submission.sh` | `c37e48447e139356a7d56d3eb49e9c3254edd3c9aa24b52e29d0ec532e73e06a` |

本 repo 的程式碼不含官方資料。訓練資料請由主辦單位的 GitHub（https://github.com/AILAB-NDHU/aicup2026-go-dataset ）下載，測試題請由競賽頁面取得。權重壓縮檔內含部分由官方資料整理出的檔案，僅供重現本隊的競賽結果。
