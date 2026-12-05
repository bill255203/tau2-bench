# Banking Post-Verifier：問題與修正摘要

## 遇到的問題

- **Verifier 判斷正確，但可能降低任務完成率：** Task 007 中，Verifier 正確攔下沒有文件支持的促銷與信用卡資訊；然而額外的修正回合拉長了對話，最後 user simulator 在任務完成前停止。
- **Agent 未必會遵循 Verifier feedback：** Task 015 中，Verifier 正確識別虛構的 referral program 與未經確認的工具操作，但 Agent 在收到 feedback 後仍重複相近的錯誤提案，原本只有一次 revision 機會，因此整個任務被終止。
- **Trusted Event Log 的相關證據被裁切：** Task 041 中，完整 log 其實包含 transaction lookup，但送給 Verifier 的裁切版本遺漏了該事件。discoverable tool 的 arguments 又是 JSON 字串，舊邏輯無法抽出其中的 transaction ID，導致 Verifier 誤以為 ID 沒有來源。
- **Feedback 同時包含太多修正要求：** Verifier 有時會一次要求查 transaction、搜尋政策、修改 eligibility 判斷及調整 dispute action。Agent 容易只修正部分問題、重複原計畫，或在修正途中耗盡回合。

## 本次完成的修正

- **改善事件識別：** event selection 現在會遞迴解析 discoverable-tool arguments 中的 JSON 字串，抽出 transaction ID、account ID 等識別值，讓較早但相關的事件可以被保留。
- **保留 Banking 關鍵事件：** Banking verifier 現在會保留所有與 customer account、transaction、dispute history、identity verification 有關的 trusted events，不再只依賴最近八筆事件。
- **增加 recovery 機會：** `verifier-max-revisions` 從 1 提高到 2，讓 Agent 在第一次修正不完整時，仍可根據第二次 feedback 恢復任務。
- **縮小 feedback 範圍：** Prompt 要求每次只指出一個最高優先、可直接執行的修正；其他尚未完成的工作放入 `unmet_goals`，避免要求 Agent 一次重新規劃整個任務。
- **採用風險分級 enforcement：** revision 用完後，高風險 write、未知工具，以及虛構金融數字、政策承諾、隱私洩漏等高風險文字會 fail closed；政策搜尋、已知 read recovery 與明確標記為低風險的文字分歧則 fail open，並保留在 audit record。

## 結論

這次結果顯示，主要問題不只是 Verifier 是否能抓到錯誤，也包括它是否取得完整證據，以及 Agent 能否在有限回合內正確採用 feedback。因此後續評估除了 final task reward，也應同時報告 Verifier precision、Agent correction rate、額外 turns／model calls，以及最終任務完成率。
