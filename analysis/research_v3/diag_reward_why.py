"""피드백 2번 (12/19): "부정적 핸드오버만 벌점"(neg) 학습에서 평균 RSRP 손해가 기존(ho)보다 커진 이유.

diag_reward_runs.py 결과(reward_runs.jsonl)만 다시 읽는다 (새로 학습하지 않음).
- 이상 회차 때문인가: 회차별로 neg 손해 > ho 손해인지
- 무엇이 바뀌었나: 모델 핸드오버 중 스스로 옮김 / 강제 이동 수, 강제 이동 몫
- 손해 증가와 강제 이동 증가의 상관 (회차·모델별 짝)
- 신호 벌점(λ)이 실제로 켜졌나
  ※ 새 데이터로 다시 학습한 뒤에도 같은 현상·원인인지 다시 본다 (사용자 요청 12/19).

python -B analysis/research_v3/diag_reward_why.py
출력: analysis_output/research_v3/c3/diag/reward_why.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def main():
    l = [json.loads(x) for x in open(C.OUT / "diag" / "reward_runs.jsonl", encoding="utf-8")]
    df = pd.DataFrame([dict(rw=d["reward"], pol=d["policy"], k=d["k"], loss=d["test"]["rsrp_loss"],
                            forced=d["test"]["forced"], ho=d["test"]["ho"], neg_red=d["test"]["neg_red"],
                            lam_rsrp=d["lam_at_best"][1], lam_weak=d["lam_at_best"][0]) for d in l])
    df["self"] = df.ho - df.forced
    df["forced_share"] = df.forced / df.ho
    out = {"mean": {f"{p}/{r}": g[["loss", "neg_red", "ho", "self", "forced", "forced_share"]].mean().round(3).to_dict()
                    for (p, r), g in df.groupby(["pol", "rw"])}}
    w = df.pivot_table(index=["pol", "k"], columns="rw", values=["loss", "forced", "self"])
    out["folds_neg_loss_gt_ho"] = {p: f"{int(v.sum())}/{len(v)}" for p, v in (w["loss"]["neg"] > w["loss"]["ho"]).groupby("pol")}
    dl, df_ = w["loss"]["neg"] - w["loss"]["ho"], w["forced"]["neg"] - w["forced"]["ho"]
    out["corr_dloss_dforced"] = round(float(np.corrcoef(dl, df_)[0, 1]), 3)
    hn = df[df.rw != "signal"]
    out["lambda_off_share"] = round(float(((hn.lam_rsrp < 0.01) & (hn.lam_weak < 0.01)).mean()), 3)
    out["note"] = ("neg 방식에서 강제 이동(원래 셀이 목록에서 사라져 옮김)은 판정상 '원래 셀 사라짐 = 필요'라 벌점 0, "
                   "기존 방식의 강제 이동 벌점 +3도 없음. 신호 벌점은 손해 1 dB 허용선을 넘어야 켜짐.")
    p = C.OUT / "diag" / "reward_why.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
