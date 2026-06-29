"""RUL-MuChoMusic 평가용 manifest 생성.

RUListening(강화된 distractor) + MuChoMusic(오디오 매핑·task 태그) join →
SDD 서브셋(오디오를 로컬 MTG-Jamendo 에서 확보 가능) 으로 manifest 작성.

각 항목: id, question, choices(5), correct_idx, task(genre/instrument/mood/other), audio_path
task 분류 (muchomusic 카테고리):
  genre      ← music_reasoning 에 'genre and style'
  instrument ← music_knowledge 에 'instrumentation'
  mood       ← music_reasoning 에 'mood and expression'

출력: bench/manifest_rul.json
"""
import glob
import json
import os

import pandas as pd
from huggingface_hub import hf_hub_download

# repo 루트 기준 상대경로로 기록 (이식성/개인정보). 다른 위치면 MTG_AUDIO env 로 override.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MTG_AUDIO = os.environ.get("MTG_AUDIO", os.path.join(ROOT, "datasets", "audio"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest_rul.json")


def task_of(mk, mr):
    mk, mr = str(mk), str(mr)
    if "genre and style" in mr:
        return "genre"
    if "instrumentation" in mk:
        return "instrument"
    if "mood and expression" in mr:
        return "mood"
    return "other"


def main():
    mm = pd.read_csv(hf_hub_download("mulab-mir/muchomusic", "muchomusic.csv", repo_type="dataset"))
    ru = pd.read_csv(hf_hub_download("yongyizang/RUListening", "rulistening.csv", repo_type="dataset"))
    mm = mm.set_index("question_id")

    # 로컬 MTG track → 경로 인덱스 (한 번만 glob)
    local = {}
    for p in glob.glob(f"{MTG_AUDIO}/*/*.mp3"):
        local[os.path.splitext(os.path.basename(p))[0]] = p

    items, miss, by_task = [], 0, {}
    for _, r in ru.iterrows():
        qid = r["id"]
        if qid not in mm.index:
            continue
        row = mm.loc[qid]
        if row["dataset"] != "sdd":            # SDD 만 (오디오 로컬 확보 가능)
            continue
        tid = str(row["dataset_identifier"])
        ap = local.get(tid)
        if ap is None:
            miss += 1
            continue
        choices = [r["correct_answer"], r["distractor1"], r["distractor2"],
                   r["distractor3"], r["distractor4"]]
        task = task_of(row["music_knowledge"], row["music_reasoning"])
        items.append({"id": int(qid), "question": r["question"], "choices": choices,
                      "correct_idx": 0, "task": task,
                      "audio": os.path.relpath(ap, ROOT),   # repo-relative
                      "audio_name": f"{tid}.mp3"})
        by_task[task] = by_task.get(task, 0) + 1

    with open(OUT, "w") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    print(f"[prep] SDD 로컬오디오 문제 {len(items)}개 | 오디오 없음 {miss}개")
    print(f"[prep] task별: {by_task}")
    print(f"[prep] 고유 오디오 {len({x['audio_name'] for x in items})}개 → {OUT}")


if __name__ == "__main__":
    main()
