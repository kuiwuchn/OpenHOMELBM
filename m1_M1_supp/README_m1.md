# M1 補做實驗與視覺化（12/29 報告）

放進 ~/OpenFOAM/luminer-14/run/（和 compare_aligned.py、make_foam_case.py 同一個資料夾），用 dreamer 環境、
在已載入 OpenFOAM 的 shell 裡執行。檔案：m1_supp.py（補做實驗）、m1_table.py（兩張表）、m1_videos.py（影片）。

## 建議順序
1. python m1_table.py --make-base          # 把既有 n = 60、120 的比較結果存成 m1_compare_n60/n120.txt
2. python m1_supp.py time                  # 運算時間（先跑，最輕）
3. python m1_supp.py k120                  # n = 120 夾制與 KEEP
4. python m1_supp.py u025                  # U_LBM = 0.025
5. python m1_supp.py stab                  # Re 範圍
6. python m1_supp.py n240                  # 最重，約 n = 120 的 8 倍，最後跑（可先 --dry-run 看指令）
7. python m1_table.py                      # 出表：m1_table.md／.csv／.png
8. python m1_videos.py lag --lbm al_lbm_ie5.npz --foam al_foam --out vid_lag_n60.mp4
   python m1_videos.py lag --lbm al120_lbm_ie5.npz --foam al120_foam --out vid_lag_n120.mp4
   python m1_videos.py fields --lbm al120_lbm_ie5_snaps.npz --foam al120_foam --out vid_fields_n120
   python m1_videos.py banner --inp vid_fields_n120.mp4 --out vid_fields_n120_aligned.mp4

## 會產生的檔案
m1_timing.jsonl（牆鐘時間與硬體）、m1_stab.json、m1_compare_<標籤>.txt／.png、各案例的 .lbm.log 與 OpenFOAM log。
任務會跳過已完成的案例；要重跑加 --force。任何一步失敗，其他任務照常，失敗原因看對應的 log。

## 我沒有親眼確認的地方（請先看）
- 不夾制的開關我用環境變數 HOME_OUTFLOW_ONLY=0（取自 E1.5.5 摘要）；夾制組是把它移除。若你的 lbm_hotaisle 不是這樣控制，改 m1_supp.py 的 run_lbm()。
- OpenFOAM 的時間格式與壓力出口條件沒有寫進表，要看 make_foam_case.py 產生的 system/fvSchemes、0/p 後補。
- m1_supp.py 與 m1_videos.py 的 lag／banner 我用你的 n = 60 資料測過（lag、banner、table 都有輸出）；
  實際跑 LBM 與 foamRun 的部分我沒辦法在這裡執行，只檢查了指令（--dry-run）與你貼出來的指令一致。
