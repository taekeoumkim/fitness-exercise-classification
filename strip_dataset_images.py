"""GitHub에 올리기 전에 노트북 출력에서 '데이터셋 사진'만 지웁니다.

데이터셋(AI Hub) 이미지는 재배포할 수 없어서, 사진을 보여 주는 칸에는 `dataset-images` 태그를 달아 두었습니다.
이 스크립트는 notebooks/ 안 모든 노트북에서 그 태그가 달린 칸의 출력만 비우고, 표·그래프 출력은 그대로 둡니다.
추가 패키지 없이 표준 라이브러리(json)만 씁니다.

사용법 (저장소 최상위에서):
    uv run python strip_dataset_images.py
"""

import json
from pathlib import Path

TAG = "dataset-images"
root = Path(__file__).resolve().parent

for path in sorted((root / "notebooks").glob("*.ipynb")):
    nb = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code" and TAG in cell.get("metadata", {}).get("tags", []) and cell.get("outputs"):
            cell["outputs"] = []
            cell["execution_count"] = None
            n += 1
    if n:   # Jupyter 저장 형식과 같게 (들여쓰기 1칸, 한글 그대로, 마지막 줄바꿈)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.name}: 사진 출력 {n}칸 비움")
