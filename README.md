# AIG 圖論特徵對邏輯合成預測與跨電路泛化之影響

本專題以 OpenABC-D 的 27 張 AIG 與 40,500 筆合成樣本，研究靜態圖特徵對邏輯合成結果預測的影響。透過特徵消融、電路編號與打亂重訓對照，分析已知電路與未見大型電路的表現。

## 展示網站

網站入口為 [docs/index.html](docs/index.html)。啟用 GitHub Pages 後，網站網址為
`https://zhenhengfan0103.github.io/AIG-Graph-Research/`。

## 主要檔案

- `analyze_graphs_final.py` 萃取圖特徵與執行結構反應置換檢定
- `run_final_suite.py` 執行模型消融、超參數比較、打亂對照與事後分析
- `plot_results.py` 產生五張圖表
- `results_final/` 附帶的實驗結果與環境紀錄
- `dataset_tools/` 與 `openabc_data/` 課程提供的資料工具與資料
- `docs/` GitHub Pages 展示網站

## 重現實驗

使用 Python 3.10 以上，在專案根目錄執行。以下為 Windows PowerShell 範例。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dataset_tools/check_data.py
.\.venv\Scripts\python.exe analyze_graphs_final.py
.\.venv\Scripts\python.exe run_final_suite.py
.\.venv\Scripts\python.exe plot_results.py
~~~

完整訓練需要 CPU 執行時間。套件版本可能影響模型結果，請參考
`results_final/run_metadata.json`。執行後若要更新網站，執行
`python build_site_data.py`，再提交更新後的 `docs/`。

## 來源與揭露

資料來源、授權說明與課程工具請見 [CREDITS.md](CREDITS.md)。
網站的成員分工表可在 `docs/index.html` 更新，AI 使用揭露位於 `docs/app.js` 的 `projectInfo`。
研究使用的完整 AI 工具、範圍與查核方式請由組員確認後填寫。

發布設定與網站更新方式見 [WEBSITE_GUIDE.md](WEBSITE_GUIDE.md)。
