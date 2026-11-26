# Cliff Walking：Q-learning 與 SARSA 視覺化比較

以 Sutton & Barto《Reinforcement Learning: An Introduction》Example 6.6（p.132）為題，用 Python＋tkinter 把 Q-learning 與 SARSA 在 4×12 懸崖地圖上的學習過程畫出來，讓人看得到每一步的 ε-greedy 選擇與 Q 值變化。

這是實驗室的教學教材。原始程式由學長黃昱維撰寫，我在指導老師許良政的安排下接手修改與擴充，並整理成講義。

![訓練中：藍色箭頭是利用、橙色是探索，空心圈代表撞牆](screen_training.png)

## 我做的部分

- **掉崖次數統計**：每回合記錄是否掉入懸崖，畫面即時顯示「掉入懸崖次數／回合數」。
- **慢動作觀察版**：
  - 把每一步分成兩段播放，並保留整個回合的軌跡箭頭。藍色代表利用（選最大 Q），橙色代表探索（隨機選）。
  - 這一步更新的 Q 值會標成紅色大字；撞牆時畫一個空心圈。
  - 加上暫停／繼續按鈕，以及每步延遲滑桿（0～1000 毫秒，0 = 全速）。
- **逐行註解**：每一行都加上中文說明，並標出公式符號（S、A、R、S′、A′、α、γ、ε）對應的程式變數。
- **比較實驗與講義**：兩種演算法各用不同亂數種子跑 20 次（不開畫面），整理成講義。

## 檔案

| 檔案 | 說明 |
|---|---|
| `Cliff_Walking_slow_motion.py` | 慢動作觀察版（建議從這個開始） |
| `Cliff_Walking_with_fall_count.py` | 加入掉崖次數統計的版本 |
| `Cliff_Walking_commented_new.py` | 逐行註解版 |
| `Cliff_Walking_講義_v2.docx` | 講義：題目、程式架構、執行畫面、結果與結論 |
| `cliff_walk講解.docx` | 程式流程與各段程式碼說明 |
| `Cliff_Walking_程式碼.docx` | 慢動作版完整程式碼（含行號，方便對照講義） |

## 結果

參數：α = 0.05、γ = 0.99、ε = 0.1，每次 1000 回合，各跑 20 次。

| 指標 | Q-learning | SARSA |
|---|---|---|
| 1000 回合內掉崖次數（平均／範圍） | 275（251–295） | 147（136–165） |
| 最後 100 回合平均總獎勵 | −38.7 | −21.2 |
| 最終 greedy 路線 | 貼著懸崖，13 步（20/20 次） | 隔一列，15 步（19/20 次） |

| Q-learning 訓練完成（這次掉崖 262 次） | SARSA 訓練完成（這次掉崖 153 次） |
|---|---|
| ![Q-learning](screen_qlearning.png) | ![SARSA](screen_sarsa.png) |

- **Q-learning 學到最短路，掉崖卻比較多**：它的目標值用 max，假設之後每一步都走最好的，所以學到貼著懸崖的 13 步路線。但訓練時有 10% 的機率亂走，貼著懸崖時只要亂選到「下」就會掉下去。
- **SARSA 學到較安全的路線**：它的目標值用實際會執行的下一個動作，把「偶爾會亂走」的風險算進 Q 值，所以學到多繞一列的 15 步路線。
- 這和課本的結論一致。

已知問題：`drawline()` 沿 greedy 動作畫路線時沒有步數上限，如果兩格互相指向對方就會卡住（SARSA 跑 100 次約出現 1 次）。

## 執行

```
pip install numpy
python Cliff_Walking_slow_motion.py
```

tkinter 是 Python 內建的，不用另外安裝。開啟視窗後按 Q_learn 或 SARSA 開始訓練。

## 後續

這個專案讓我看到 Q-learning 在訓練期間的危險行為，因此延伸做了 [safe-cliff-rl](https://github.com/yee-hhaa/safe-cliff-rl)：用受限 DQN，在學習過程中就控制掉崖風險。

參考：Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
