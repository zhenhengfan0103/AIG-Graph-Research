# 專題展示網站

網站位於 `docs/`，使用 HTML、CSS 與 JavaScript。網站資料取自
`results_final (1).zip`，可離線開啟 `docs/index.html`。
互動圖表使用預先產生的資料，瀏覽網站時不會執行模型訓練。

## 發布前

1. 在 `docs/index.html` 的成員表更新分工資料，在 `docs/app.js` 的 `projectInfo` 更新 AI 使用揭露。請由組員核對研究過程與數據。
2. 將 `docs/` 放到完整專案儲存庫根目錄。根目錄亦須包含三支研究腳本、`dataset_tools/`、`openabc_data/` 與 `requirements.txt`。目前 `graph(2)` 只附研究腳本與結果，需與原專案的資料工具和資料合併。
3. 將檔案提交並推送至 GitHub 公開儲存庫。在儲存庫 Settings → Pages → Build and deployment，選擇 Deploy from a branch，分支選 `main`，目錄選 `/docs`。
4. 部署完成後，開啟 Pages 顯示的網址。依課程要求將網站網址及公開儲存庫網址填入 `url.txt`。

若完整專案已有 `docs/`，請先保留原有檔案，再合併本網站內容。網站入口為 `docs/index.html`。

## 更新實驗結果

在含有 `results_final/` 的 `graph(2)` 目錄執行：

    python build_site_data.py

此腳本優先讀取 `results_final/`，否則讀取 `results_final (1).zip`。
它會更新網站資料、下載檔案及圖片。重新產圖後也請重新執行此腳本，再提交更新。
網頁可直接開啟，也可在本機以 `python -m http.server 8000 --directory docs` 提供預覽。

## 內容說明

- AIG 示意圖供教學使用，實際電路統計來自附帶的結果。
- MSE 圖表取三組種子的平均。重訓安慰劑使用單一種子。
- 網站呈現固定切分的實驗結果。跨規模與未見電路的影響仍待分離驗證。
