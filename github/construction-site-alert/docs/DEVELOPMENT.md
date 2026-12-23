# 開發說明

| 檔案 | 用途 |
|---|---|
| v3_demo.py | Streamlit 主介面、影像來源與上傳辨識 |
| browser_camera_ui.py | 瀏覽器相機控制與狀態 |
| browser_camera_runtime.py | 最新影格佇列、背景辨識與停止清理 |
| v3_pipeline.py | 共用單幀入口、模型清單、EpisodeSender |
| v4_model.py | 43 維人機特徵、V4/V4A 分數融合 |
| engine.py / v3_distance.py | 偵測、人工區域與距離規則 |
| v3_notify.py / v3_notify_dashboard.* | HTTP、SQLite、本機值班台 |
| start_v4.py / run_v4.cmd | 環境檢查與啟動 |
| v5_stream.py / v5_webhook.py | CLI 相機／影片、選用外部事件轉送 |
| augment_experiment.py / v4_practice_train.py | 圖像擴增實驗／快取特徵重訓 |

相機 callback 不可呼叫 Streamlit API；沿用共用模型鎖，停止觀測不可當作安全解除。
優先驗收 Chrome/Edge 實體鏡頭、停止後釋放、重新啟動，以及真實連續影片的延遲與誤報／漏報。
網頁相機目前距離模式為 off；公尺校正在上傳介面。場景選項不代表已訓練吊車或機械運作狀態分類器。

## 資料相關流程

原先 `results/` 下的大型特徵快取與逐張偵測紀錄不在 Git。
`v4_practice_train.py` 至少需要原始 `results/v4_model/` 的 train/val/external_features.npz、selection_lock.json，
以及 `results/optimization_v2/val_detections.jsonl`，且雜湊須符合鎖定紀錄。
`augment_experiment.py` 還需要原始照片與訓練偵測紀錄。
資料集取得後先使用 `v4_import_dataset.py` 匯入，並依原專案流程建立或還原所需紀錄。
本 Git 版本保留訓練程式，但不承諾只安裝套件即可重現所有資料流程。

Demo 的 requirements.txt / requirements_v3.txt 使用 NumPy 2.5.5。
早期擴增實驗 requirements_augmentation.txt 使用 NumPy 2.4.6，請在獨立環境重現，避免混裝。
原擴增記錄使用 Python 3.11；目前一鍵 Demo 啟動器要求 Python 3.12。

## 資料夾調整

相較桌面版，範例素材移至 `assets/demo/`，歷史評估摘要放在 `docs/results/`。
執行產物仍寫入被 Git 忽略的 `outputs/`、`results/`。本機環境與私密檔請保持不追蹤。
目前只整理發布所需的路徑與資料邊界，未修改模型權重或風險門檻。
