"""
피트니스 운동 분류 분석 앱 (Streamlit)

노트북 01~07에서 학습·저장한 ResNet18 모델과 결과 파일을 읽어서
예측 · 관절 · 전처리 실험 · Grad-CAM · 성능을 화면에서 확인합니다.

[실행] (이 파일이 있는 저장소 폴더에서)
    uv run streamlit run app.py
    새로 올린 사진의 관절 찾기(YOLO Pose)는 ultralytics를 씀 (pyproject.toml에 포함, 처음 쓸 때 yolov8n-pose.pt 자동 다운로드)

[필요한 파일] 노트북을 실행하면 만들어집니다
    fitness_re_dataset/                  정제 데이터셋 (metadata.csv, class_mapping.csv, keypoints.csv, images/)
    models/<실험 이름>.pt                 학습한 가중치 (Val Macro F1이 가장 높은 Epoch)
    results/runs/<실험 이름>/             summary.json, history.csv, val_predictions.csv
    results/person_boxes.csv             사람 박스 (Faster R-CNN)
    results/07_final_model_*.csv         최종 모델 Test 결과 (노트북 07에서 1회 평가)

[원칙]
    - 학습하지 않고, 저장된 가중치와 결과 파일만 읽습니다.
    - 추론 전처리는 각 실험의 Val 전처리와 같게 합니다.
    - 파일이 없으면 결과를 만들어 내지 않고, 무엇이 없는지 화면에 보여 줍니다.
    - 관절 좌표(keypoints.csv)는 분석에만 쓰고 모델 입력으로 쓰지 않습니다.
    - 데이터셋 이미지는 Train·Val만 고를 수 있습니다 (Test는 노트북 07에서 최종 모델로 1회만 평가).
"""

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

try:
    import plotly.express as px
except ImportError:
    px = None

# =============================================================================
# 1. 경로 · 설정
# =============================================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "fitness_re_dataset"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
MODELS_DIR = ROOT / "models"
BOX_CSV = RESULTS_DIR / "person_boxes.csv"
FINAL = "ema_mix0.4_e20"                     # 최종 모델 (노트북 07)
DEFAULT_COMPARE = [FINAL, "r0_e20", "pc320_aug_full_e20", "native_aug_full_e20"]
YOLO_POSE = "yolov8n-pose.pt"                # 새 사진의 관절 찾기용 (선택, 처음 실행 때 자동 다운로드)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PAD_RGB = (124, 116, 104)                    # 패딩 색 = ImageNet 평균색 (학습 때와 같음)
UNSURE_TOP1, UNSURE_GAP = 0.5, 0.2           # 1등 확률이 0.5 미만이거나 1·2등 차이가 0.2 미만이면 '판단 주의' (임의 기준)
MIN_BOX = 16

STAGE = [("native", "02 전이학습 방식"), ("blur224", "04 부분 크롭(블러 224)"), ("pc320", "03·04 사람 크롭"),
         ("r0_", "05 학습 안정화"), ("ema", "06 EMA·Mixup"), ("mix", "06 EMA·Mixup")]
STRATEGY_KO = {"scratch": "Scratch", "fe": "Feature Extraction", "partial": "Partial FT", "full": "Full FT"}

# 관절 24개 (keypoints.csv 순서. 앞 17개는 COCO 순서 = YOLO Pose와 같음)
JOINTS = ["Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear",
          "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist",
          "Left Hip", "Right Hip", "Left Knee", "Right Knee", "Left Ankle", "Right Ankle",
          "Neck", "Left Palm", "Right Palm", "Back", "Waist", "Left Foot", "Right Foot"]
J = {n: i for i, n in enumerate(JOINTS)}
JOINT_KO = {"Nose": "코", "Left Eye": "왼눈", "Right Eye": "오른눈", "Left Ear": "왼귀", "Right Ear": "오른귀",
            "Left Shoulder": "왼어깨", "Right Shoulder": "오른어깨", "Left Elbow": "왼팔꿈치", "Right Elbow": "오른팔꿈치",
            "Left Wrist": "왼손목", "Right Wrist": "오른손목", "Left Hip": "왼골반", "Right Hip": "오른골반",
            "Left Knee": "왼무릎", "Right Knee": "오른무릎", "Left Ankle": "왼발목", "Right Ankle": "오른발목",
            "Neck": "목", "Left Palm": "왼손바닥", "Right Palm": "오른손바닥", "Back": "등", "Waist": "허리",
            "Left Foot": "왼발", "Right Foot": "오른발"}
PART_JOINTS = {
    "머리": ["Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear"],
    "상체": ["Neck", "Left Shoulder", "Right Shoulder"],
    "팔": ["Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist", "Left Palm", "Right Palm"],
    "몸통": ["Back", "Waist"],
    "골반": ["Left Hip", "Right Hip"],
    "하체": ["Left Knee", "Right Knee", "Left Ankle", "Right Ankle", "Left Foot", "Right Foot"],
}
PART_OF = {j: p for p, js in PART_JOINTS.items() for j in js}
PART_COLOR = {"머리": "#F4A261", "상체": "#E76F51", "팔": "#2A9D8F", "몸통": "#8E7DBE", "골반": "#E9C46A", "하체": "#3A86FF"}
EDGES = [("Nose", "Left Eye"), ("Nose", "Right Eye"), ("Left Eye", "Left Ear"), ("Right Eye", "Right Ear"),
         ("Nose", "Neck"), ("Neck", "Left Shoulder"), ("Neck", "Right Shoulder"),
         ("Left Shoulder", "Left Elbow"), ("Left Elbow", "Left Wrist"), ("Left Wrist", "Left Palm"),
         ("Right Shoulder", "Right Elbow"), ("Right Elbow", "Right Wrist"), ("Right Wrist", "Right Palm"),
         ("Neck", "Back"), ("Back", "Waist"), ("Left Shoulder", "Left Hip"), ("Right Shoulder", "Right Hip"),
         ("Waist", "Left Hip"), ("Waist", "Right Hip"), ("Left Hip", "Right Hip"),
         ("Left Hip", "Left Knee"), ("Left Knee", "Left Ankle"), ("Left Ankle", "Left Foot"),
         ("Right Hip", "Right Knee"), ("Right Knee", "Right Ankle"), ("Right Ankle", "Right Foot")]
ANGLES = {  # (끝점, 꼭짓점, 끝점)
    "왼쪽 팔꿈치": ("Left Shoulder", "Left Elbow", "Left Wrist"),
    "오른쪽 팔꿈치": ("Right Shoulder", "Right Elbow", "Right Wrist"),
    "왼쪽 무릎": ("Left Hip", "Left Knee", "Left Ankle"),
    "오른쪽 무릎": ("Right Hip", "Right Knee", "Right Ankle"),
    "왼쪽 골반": ("Left Shoulder", "Left Hip", "Left Knee"),
    "오른쪽 골반": ("Right Shoulder", "Right Hip", "Right Knee"),
    "왼쪽 어깨": ("Left Elbow", "Left Shoulder", "Left Hip"),
    "오른쪽 어깨": ("Right Elbow", "Right Shoulder", "Right Hip"),
}
FEATURES = {  # 거리는 몸통 길이(어깨 중심~골반 중심)로 나눠 사람 크기 영향을 줄임
    "elbow_angle": "팔꿈치 각도 (좌우 평균, °)",
    "knee_angle": "무릎 각도 (좌우 평균, °)",
    "hip_angle": "골반 각도 (좌우 평균, °)",
    "shoulder_angle": "어깨 각도 (좌우 평균, °)",
    "trunk_tilt": "몸통 기울기 (0°=수직, 90°=수평)",
    "wrist_dist": "양 손목 거리 (÷몸통)",
    "ankle_dist": "양 발목 거리 (÷몸통)",
    "wrist_hip_dist": "손목–골반 거리 (좌우 평균, ÷몸통)",
    "wrist_rel_y": "손목 높이 − 어깨 높이 (÷몸통, +면 손목이 아래)",
}
ROI_JOINTS = {  # ROI 실험용 관절 묶음
    "사람 박스 (모델 기본 전처리)": None,
    "전신 (관절 전체)": JOINTS,
    "상체": ["Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist",
             "Left Hip", "Right Hip"],
    "손목": ["Left Wrist", "Right Wrist", "Left Elbow", "Right Elbow", "Left Palm", "Right Palm"],
    "허리": ["Waist", "Back", "Left Hip", "Right Hip"],
    "무릎": ["Left Hip", "Right Hip", "Left Knee", "Right Knee", "Left Ankle", "Right Ankle"],
}


# =============================================================================
# 2. 데이터 불러오기
# =============================================================================
@st.cache_resource(show_spinner="데이터 불러오는 중…")
def load_data():
    """메타데이터 · 클래스 이름 · 관절 좌표 · 사람 박스를 한 번만 읽음. 없는 파일은 msgs에 기록"""
    D = dict(meta=None, class_names=None, kps={}, boxes={}, msgs=[])
    if not (DATA_DIR / "metadata.csv").exists():
        D["msgs"].append(f"데이터가 없어요: {DATA_DIR}")
        return D
    meta = pd.read_csv(DATA_DIR / "metadata.csv", encoding="utf-8-sig")
    meta = meta[[(DATA_DIR / p).exists() for p in meta.image_path]].reset_index(drop=True)   # 이미지 파일이 있는 행만
    D["meta"] = meta
    cm_path = DATA_DIR / "class_mapping.csv"
    if cm_path.exists():
        cm = pd.read_csv(cm_path, encoding="utf-8-sig").sort_values("target_id")
        D["class_names"] = cm.exercise.astype(str).tolist()
    else:
        D["class_names"] = meta.drop_duplicates("target_id").sort_values("target_id").exercise.tolist()

    # 관절: 이미지 × 관절 한 줄씩(long) → {image_id: (24, 2) 배열}. 384×216 기준 좌표(x/y_resized_estimate)
    kp_path = DATA_DIR / "keypoints.csv"
    if kp_path.exists():
        kp = pd.read_csv(kp_path, encoding="utf-8-sig",
                         usecols=["image_id", "joint_name", "x_resized_estimate", "y_resized_estimate", "point_status"])
        kp = kp[kp.point_status == "ok"]
        X = kp.pivot_table(index="image_id", columns="joint_name", values="x_resized_estimate").reindex(columns=JOINTS)
        Y = kp.pivot_table(index="image_id", columns="joint_name", values="y_resized_estimate").reindex(columns=JOINTS)
        D["kps"] = dict(zip(X.index, np.stack([X.to_numpy(float), Y.loc[X.index].to_numpy(float)], -1)))
    else:
        D["msgs"].append("keypoints.csv가 없어 관절 기능이 꺼져요")

    if BOX_CSV.exists():
        bx = pd.read_csv(BOX_CSV, encoding="utf-8-sig")
        D["boxes"] = {r.image_id: (None if pd.isna(r.x1) else (r.x1, r.y1, r.x2, r.y2)) for r in bx.itertuples()}
    else:
        D["msgs"].append("results/person_boxes.csv가 없어 사람 박스를 그때그때 검출해요 (느림)")
    return D


def cname(i):
    names = load_data()["class_names"]
    return f"{int(i)} {names[int(i)]}" if names and 0 <= int(i) < len(names) else str(i)


def open_image(rel_path):
    return Image.open(DATA_DIR / rel_path).convert("RGB")


# =============================================================================
# 3. 모델 목록 · 전처리 · 추론
# =============================================================================
def prep_of(name):
    """실험 이름 → Val 전처리 (노트북과 같음)"""
    if name.startswith("native"):
        return dict(crop="none", margin=0.0, size=None, desc="원본 384×216 그대로")
    if name.startswith("blur224"):
        return dict(crop="blur", margin=0.2, size=224, desc="사람 박스 바깥 블러 → 224 패딩")
    margin = {"r0_m15_e20": 0.15, "r0_m50_e20": 0.5}.get(name, 0.3)
    return dict(crop="person", margin=margin, size=320, desc=f"사람 크롭(여백 {margin:.0%}) → 320 패딩")


def stage_of(name):
    return next((s for p, s in STAGE if name.startswith(p)), "-")


@st.cache_resource(show_spinner=False)
def model_registry():
    """가중치(models/<이름>.pt)와 결과(summary.json)가 모두 있는 실험만 목록에 넣음"""
    reg = {}
    for sj in sorted(RUNS_DIR.glob("*/summary.json")):
        name = sj.parent.name
        if not (MODELS_DIR / f"{name}.pt").exists():
            continue
        s = json.loads(sj.read_text(encoding="utf-8"))
        star = " ★최종" if name == FINAL else ""
        reg[name] = dict(name=name, summary=s, path=MODELS_DIR / f"{name}.pt", **prep_of(name),
                         short=f"{s.get('note') or name}{star}", label=f"{name}{star} · {s.get('note', '')}")
    return reg


@st.cache_resource(show_spinner=False)
def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="모델 가중치 불러오는 중…")
def load_model(name):
    """저장 형식: 일반 ResNet18 state_dict (fc.weight, fc.bias). Dropout은 평가 때 동작하지 않아 없어도 같은 결과"""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(load_data()["class_names"]))
    m.load_state_dict(torch.load(model_registry()[name]["path"], map_location="cpu", weights_only=True))
    return m.to(get_device()).eval()


@st.cache_resource(show_spinner="사람 검출 모델(Faster R-CNN) 불러오는 중… (처음엔 다운로드)")
def load_detector():
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    return fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).to(get_device()).eval()


def detect_person(img, score=0.7):
    """노트북과 같은 규칙: 'person' 중 점수 > 0.7, 여러 명이면 면적이 가장 큰 사람. 없으면 None"""
    import torch
    from torchvision.transforms.functional import to_tensor
    with torch.no_grad():
        o = load_detector()([to_tensor(img).to(get_device())])[0]
    keep = (o["labels"] == 1) & (o["scores"] > score)
    b = o["boxes"][keep].cpu().numpy()
    if not len(b):
        return None
    j = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
    return tuple(float(v) for v in b[j])


def person_box(ctx):
    """데이터셋 이미지는 저장된 박스(학습 때와 같음), 새 사진은 그 자리에서 검출. 반환: (box 또는 None, 설명)"""
    if ctx["mode"] == "dataset":
        boxes = load_data()["boxes"]
        if ctx["image_id"] in boxes:
            b = boxes[ctx["image_id"]]
            return b, "저장된 사람 박스" if b is not None else "사람 미검출 → 원본 전체 (학습 때와 같음)"
    key = ("box", ctx["key"])
    if key not in st.session_state:
        with st.spinner("Faster R-CNN으로 사람 찾는 중…"):
            st.session_state[key] = detect_person(ctx["img"])
    b = st.session_state[key]
    return b, "Faster R-CNN 박스 (실시간 검출)" if b is not None else "사람 못 찾음 → 원본 전체"


def crop_region(size, box, margin):
    """박스 가로·세로에 margin 비율 여백을 붙인 영역 (L, T, R, B). 박스가 없으면 원본 전체"""
    W, H = size
    if box is None:
        return 0, 0, W, H
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (max(0, round(x1 - w * margin)), max(0, round(y1 - h * margin)),
            min(W, round(x2 + w * margin)), min(H, round(y2 + h * margin)))


def blur_outside_box(img, box, radius=8, margin=0.20, feather=8):
    """사람 박스(+여백) 바깥만 가우시안 블러 (노트북 04와 같음)"""
    if box is None:
        return img
    w, h = img.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    alpha = Image.new("L", (w, h), 0)
    alpha.paste(255, (max(0, int(x1 - bw * margin)), max(0, int(y1 - bh * margin)),
                      min(w, int(x2 + bw * margin)), min(h, int(y2 + bh * margin))))
    alpha = alpha.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(img, img.filter(ImageFilter.GaussianBlur(radius)), alpha)


def letterbox(img, size):
    """비율 유지로 긴 변을 size에 맞추고 남는 곳은 평균색으로 채워 정사각형으로"""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = round(w * s), round(h * s)
    canvas = Image.new("RGB", (size, size), PAD_RGB)
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
    return canvas


def letterbox_geom(region, size):
    """잘라낸 영역 → size×size 패딩 이미지로 갈 때의 좌표 변환 값 (L, T, 배율, x 시작, y 시작)"""
    L, T, R, B = region
    cw, ch = max(1, R - L), max(1, B - T)
    s = size / max(cw, ch)
    nw, nh = round(cw * s), round(ch * s)
    return L, T, nw / cw, (size - nw) // 2, (size - nh) // 2


def to_input_coords(pts, geom):
    """원본 좌표 → 모델 입력 이미지 좌표"""
    if pts is None:
        return None
    L, T, s, ox, oy = geom
    return (np.asarray(pts, float) - [L, T]) * s + [ox, oy]


def to_tensor_norm(img):
    import torch
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32))


def prepare_input(e, img, box, region=None):
    """원본 + 사람 박스 → (모델 입력 텐서, 모델이 보는 이미지, 좌표 변환 값). region을 주면 그 영역을 대신 자름"""
    if e["crop"] == "none" and region is None:
        return to_tensor_norm(img), img, (0, 0, 1.0, 0, 0)
    if e["crop"] == "blur" and region is None:
        shown = letterbox(blur_outside_box(img, box), e["size"])
        return to_tensor_norm(shown), shown, letterbox_geom((0, 0, img.width, img.height), e["size"])
    if region is None:
        region = crop_region(img.size, box, e["margin"])
    size = e["size"] or 320
    shown = letterbox(img.crop(region), size)
    return to_tensor_norm(shown), shown, letterbox_geom(region, size)


def infer(name, x):
    """softmax 확률(12,)과 추론 시간(ms, 모델 순전파만)"""
    import torch
    model, dev = load_model(name), get_device()
    with torch.no_grad():
        xb = x.unsqueeze(0).to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(xb)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
    return torch.softmax(logits.float(), 1)[0].cpu().numpy(), ms


def run_model(e, ctx):
    """이미지 한 장을 모델의 Val 전처리로 추론 (결과는 session_state에 저장해 다시 계산하지 않음)"""
    cache = st.session_state.setdefault("pred_cache", {})
    k = (e["name"], ctx["key"])
    if k not in cache:
        box, how = person_box(ctx) if e["crop"] != "none" else (None, "크롭 없음 (원본 그대로)")
        x, shown, geom = prepare_input(e, ctx["img"], box)
        prob, ms = infer(e["name"], x)
        cache[k] = dict(prob=prob, ms=ms, x=x, shown=shown, geom=geom, box=box, how=how)
    return cache[k]


def gradcam(name, x, cls):
    """Grad-CAM: layer4 출력의 기울기 평균을 가중치로 활성화 지도를 만듦 (0~1, 입력 크기)"""
    import torch
    import torch.nn.functional as F
    model, dev = load_model(name), get_device()
    store = {}

    def hook(_m, _i, out):
        out.retain_grad()
        store["a"] = out

    h = model.layer4.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            xb = x.unsqueeze(0).to(dev).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(xb)
            logits[0, cls].backward()
    finally:
        h.remove()
    a, g = store["a"], store["a"].grad
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = (cam / cam.max() if cam.max() > 0 else cam).detach().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return cam


def heat_overlay(base, cam, alpha=0.45):
    from matplotlib import colormaps
    heat = Image.fromarray((colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)).resize(base.size)
    return heat, Image.blend(base.convert("RGB"), heat, alpha)


# =============================================================================
# 4. 결과 파일 읽기
# =============================================================================
@st.cache_data(show_spinner=False)
def load_preds(name):
    """노트북이 저장한 Val 예측 (최고 Epoch). 없으면 None"""
    p = RUNS_DIR / name / "val_predictions.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, encoding="utf-8-sig")
    d["correct"] = d["correct"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return d


@st.cache_data(show_spinner=False)
def load_history(name):
    p = RUNS_DIR / name / "history.csv"
    return pd.read_csv(p) if p.exists() else None


def summary_table():
    rows = []
    for name, e in model_registry().items():
        s = e["summary"]
        rows.append({"단계": stage_of(name), "실험": name, "설명": s.get("note", ""),
                     "학습 방식": STRATEGY_KO.get(s.get("strategy"), s.get("strategy")), "전처리": e["desc"],
                     "Epoch": s.get("epochs"), "Dropout": s.get("dropout", 0), "Mixup α": s.get("mixup", 0),
                     "EMA": s.get("ema_decay", 0), "Val Macro F1": s.get("val_macro_f1"),
                     "마지막 5 평균": s.get("val_macro_f1_last5"), "Val Acc": s.get("val_accuracy"),
                     "Train F1(재평가)": s.get("train_macro_f1_clean"), "과적합 격차": s.get("overfit_gap"),
                     "최고 Epoch": s.get("best_epoch"), "학습 시간(분)": s.get("minutes")})
    return pd.DataFrame(rows)


# =============================================================================
# 5. 관절 계산 (각도 · 거리 · 특징)
# =============================================================================
def _pt(kp, name):
    return kp[J[name]] if kp is not None else np.array([np.nan, np.nan])


def _mid(kp, a, b):
    pa, pb = _pt(kp, a), _pt(kp, b)
    if np.isnan(pa).any():
        return pb
    if np.isnan(pb).any():
        return pa
    return (pa + pb) / 2


def angle3(a, b, c):
    """세 점 a-b-c에서 b의 2D 각도(°). 점이 없으면 NaN"""
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if np.isnan(n) or n < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def trunk_tilt(kp):
    """골반 중심→어깨 중심 벡터가 수직(위쪽)과 이루는 각 (0°=서 있음, 90°=수평)"""
    sh = _mid(kp, "Left Shoulder", "Right Shoulder")
    if np.isnan(sh).any():
        sh = _pt(kp, "Neck")
    hp = _mid(kp, "Left Hip", "Right Hip")
    if np.isnan(hp).any():
        hp = _pt(kp, "Waist")
    v = sh - hp
    if np.isnan(v).any() or np.linalg.norm(v) < 1e-6:
        return np.nan
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1])))


def torso_len(kp):
    d = float(np.linalg.norm(_mid(kp, "Left Shoulder", "Right Shoulder") - _mid(kp, "Left Hip", "Right Hip")))
    return d if d > 1 else np.nan


def joint_angles(kp):
    out = {k: angle3(_pt(kp, a), _pt(kp, b), _pt(kp, c)) for k, (a, b, c) in ANGLES.items()}
    out["몸통 기울기"] = trunk_tilt(kp)
    return out


def _dist(kp, a, b):
    return float(np.linalg.norm(_pt(kp, a) - _pt(kp, b)))


def body_features(kp):
    ang, t = joint_angles(kp), torso_len(kp)
    with np.errstate(all="ignore"):
        wr = np.nanmean([_pt(kp, "Left Wrist")[1], _pt(kp, "Right Wrist")[1]])
        sh = np.nanmean([_pt(kp, "Left Shoulder")[1], _pt(kp, "Right Shoulder")[1]])
        return {
            "elbow_angle": np.nanmean([ang["왼쪽 팔꿈치"], ang["오른쪽 팔꿈치"]]),
            "knee_angle": np.nanmean([ang["왼쪽 무릎"], ang["오른쪽 무릎"]]),
            "hip_angle": np.nanmean([ang["왼쪽 골반"], ang["오른쪽 골반"]]),
            "shoulder_angle": np.nanmean([ang["왼쪽 어깨"], ang["오른쪽 어깨"]]),
            "trunk_tilt": ang["몸통 기울기"],
            "wrist_dist": _dist(kp, "Left Wrist", "Right Wrist") / t,
            "ankle_dist": _dist(kp, "Left Ankle", "Right Ankle") / t,
            "wrist_hip_dist": np.nanmean([_dist(kp, "Left Wrist", "Left Hip"), _dist(kp, "Right Wrist", "Right Hip")]) / t,
            "wrist_rel_y": (wr - sh) / t,
        }


@st.cache_data(show_spinner="전체 이미지의 관절 특징 계산 중…")
def feature_table():
    import warnings
    D = load_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = [dict(image_id=i, **body_features(a)) for i, a in D["kps"].items()]
    keep = ["image_id", "split", "target_id", "exercise", "camera", "frame_no", "clip_id"]
    meta = D["meta"][D["meta"].split.isin(["train", "val"])]
    return meta[keep].merge(pd.DataFrame(rows), on="image_id", how="inner")


def distance_table(kp):
    t = torso_len(kp)
    pairs = [("양 손목", "Left Wrist", "Right Wrist"), ("양 발목", "Left Ankle", "Right Ankle"),
             ("어깨 너비", "Left Shoulder", "Right Shoulder"), ("골반 너비", "Left Hip", "Right Hip"),
             ("왼손목–왼골반", "Left Wrist", "Left Hip"), ("오른손목–오른골반", "Right Wrist", "Right Hip"),
             ("왼손목–왼어깨", "Left Wrist", "Left Shoulder"), ("오른손목–오른어깨", "Right Wrist", "Right Shoulder")]
    rows = [dict(구간=n, 거리_px=round(_dist(kp, a, b), 1), 몸통대비=round(_dist(kp, a, b) / t, 2)) for n, a, b in pairs]
    rows.append(dict(구간="몸통 길이 (기준)", 거리_px=round(t, 1) if not np.isnan(t) else np.nan, 몸통대비=1.0))
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="YOLO Pose 불러오는 중… (처음엔 다운로드)")
def load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    return YOLO(YOLO_POSE)


def yolo_keypoints(img, conf=0.3):
    """새 사진용: YOLO Pose(COCO 17점) → 24점 배열. 목·허리·등은 주변 관절로 추정(est), 손바닥·발은 없음"""
    yolo = load_yolo()
    if yolo is None:
        return None, set(), "ultralytics 미설치"
    r = yolo(img, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return None, set(), "사람을 못 찾음"
    b = r.boxes.xyxy.cpu().numpy()
    j = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
    xy = r.keypoints.xy[j].cpu().numpy().astype(float)
    c = r.keypoints.conf[j].cpu().numpy() if r.keypoints.conf is not None else np.ones(17)
    xy[c < conf] = np.nan
    kp = np.full((24, 2), np.nan)
    kp[:17] = xy
    est = set()
    for name, a, b2 in (("Neck", "Left Shoulder", "Right Shoulder"), ("Waist", "Left Hip", "Right Hip")):
        m = _mid(kp, a, b2)
        if not np.isnan(m).any():
            kp[J[name]] = m
            est.add(name)
    if {"Neck", "Waist"} <= est:
        kp[J["Back"]] = (kp[J["Neck"]] + kp[J["Waist"]]) / 2
        est.add("Back")
    return kp, est, "YOLO Pose"


# =============================================================================
# 6. 그리기
# =============================================================================
def _font(size=13):
    for f in ("malgun.ttf", "C:/Windows/Fonts/malgun.ttf", "NanumGothic.ttf", "AppleGothic.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_pose(img, kp=None, parts=None, names=False, est=(), boxes=(), width=760, show_kp=True, show_skel=True):
    """이미지 위에 관절점 · Skeleton · 박스를 그림. est(추정 관절)는 속이 빈 원"""
    img = img.convert("RGB")
    sc = width / img.width
    canvas = img.resize((width, max(1, round(img.height * sc))), Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(canvas)
    parts = set(parts or PART_JOINTS)
    if kp is not None:
        p = np.asarray(kp, float) * sc
        ok = {n: (PART_OF[n] in parts and not np.isnan(p[J[n]]).any()) for n in JOINTS}
        if show_skel:
            for a, b in EDGES:
                if ok[a] and ok[b]:
                    d.line([tuple(p[J[a]]), tuple(p[J[b]])], fill=PART_COLOR[PART_OF[a]], width=3)
        if show_kp:
            f = _font(13)
            for n in JOINTS:
                if not ok[n]:
                    continue
                x, y = p[J[n]]
                col = PART_COLOR[PART_OF[n]]
                if n in est:
                    d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
                else:
                    d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col, outline="white")
                if names:
                    d.text((x + 6, y - 7), JOINT_KO[n] + ("*" if n in est else ""), fill="white", font=f,
                           stroke_width=2, stroke_fill="black")
    for box, col, label in boxes:
        if box is None:
            continue
        x1, y1, x2, y2 = [v * sc for v in box]
        d.rectangle([x1, y1, x2, y2], outline=col, width=3)
        if label:
            d.text((x1 + 4, y1 + 3), label, fill="white", font=_font(14), stroke_width=2, stroke_fill=col)
    return canvas


# =============================================================================
# 7. 이미지 선택 (데이터셋 / 새 사진) — 페이지를 옮겨도 선택 유지
# =============================================================================
def _random_pick(widget_key, options):
    st.session_state[widget_key] = options[np.random.randint(len(options))]


def image_picker(page):
    """이미지 하나를 골라 ctx(dict)로 반환. 데이터셋이면 정답·관절이 붙음"""
    D, S = load_data(), st.session_state
    P = S.setdefault("pick", dict(mode="dataset", split="val", cls=-1, wrong=False, image_id=None))
    modes = {"dataset": "📂 데이터셋 이미지", "upload": "⬆️ 새 사진 올리기"}
    c0, c1, c2, c3 = st.columns([1.3, 0.8, 1.4, 1])
    mode = c0.radio("입력 방식", list(modes), format_func=modes.get, index=list(modes).index(P["mode"]), key=f"{page}_mode")
    P["mode"] = mode

    if mode == "dataset":
        if D["meta"] is None:
            st.error("데이터셋을 못 불러왔어요. 사이드바의 '파일 상태'를 확인하세요.")
            return None
        meta = D["meta"]
        splits = ["val", "train"]
        split = c1.selectbox("분할", splits, index=splits.index(P["split"]) if P["split"] in splits else 0,
                             key=f"{page}_split", help="Test는 노트북 07에서 최종 모델로 1회만 평가해 여기서는 고를 수 없어요.")
        cls_opts = [-1] + list(range(len(D["class_names"])))
        cls = c2.selectbox("운동", cls_opts, index=cls_opts.index(P["cls"]) if P["cls"] in cls_opts else 0,
                           format_func=lambda i: "전체" if i < 0 else cname(i), key=f"{page}_cls")
        sub = meta[meta.split == split]
        if cls >= 0:
            sub = sub[sub.target_id == cls]
        wrong = False
        base = S.get("base")
        pr = load_preds(base) if base else None
        if split == "val" and pr is not None:
            wrong = c3.toggle("기준 모델 오답만", value=P["wrong"], key=f"{page}_wrong")
            if wrong:
                sub = sub[sub.image_id.isin(pr.loc[~pr.correct, "image_id"])]
        P.update(split=split, cls=cls, wrong=wrong)
        if not len(sub):
            st.warning("조건에 맞는 이미지가 없어요.")
            return None
        ids = sub.image_id.tolist()
        info = sub.set_index("image_id")
        wkey = f"{page}_img_{split}_{cls}_{wrong}"
        if wkey not in S and P["image_id"] in ids:
            S[wkey] = P["image_id"]

        def fmt(i):
            r = info.loc[i]
            return f"{i} · {D['class_names'][int(r.target_id)]} · 카메라 {r.camera} · 프레임 {r.frame_no}"

        cc1, cc2 = st.columns([5, 1])
        image_id = cc1.selectbox(f"이미지 ({len(ids):,}장)", ids, key=wkey, format_func=fmt)
        cc2.button("🎲 랜덤", key=f"{page}_rand", on_click=_random_pick, args=(wkey, ids), width="stretch")
        P["image_id"] = image_id
        r = info.loc[image_id]
        kp = D["kps"].get(image_id)
        return dict(mode="dataset", key=f"ds:{image_id}", image_id=image_id, img=open_image(r.image_path),
                    true_id=int(r.target_id), row=r, kp=kp, kp_src="keypoints.csv" if kp is not None else None, kp_est=set())

    # 새 사진: 데이터셋 이미지(384×216)와 크기를 맞추려고 긴 변을 384로 줄임
    f = c1.file_uploader("운동 사진 (jpg/png)", type=["jpg", "jpeg", "png"], key=f"{page}_up")
    if f is not None:
        raw = f.getvalue()
        S["upload"] = dict(raw=raw, name=f.name, md5=hashlib.md5(raw).hexdigest())
    up = S.get("upload")
    if not up:
        st.info("사진을 올려 주세요. 새 사진에는 정답 정보가 없어 정답 여부는 표시하지 않아요.")
        return None
    if f is None:
        c2.caption(f"이전에 올린 사진 사용 중: {up['name']}")
    ctxs = S.setdefault("upload_ctx", {})
    if up["md5"] not in ctxs:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(up["raw"]))).convert("RGB")
        img.thumbnail((384, 384))
        with st.spinner("YOLO Pose로 관절 찾는 중…"):
            kp, est, how = yolo_keypoints(img)
        ctxs[up["md5"]] = dict(mode="upload", key=f"up:{up['md5']}", image_id=None, img=img, true_id=None, row=None,
                               kp=kp, kp_src=how if kp is not None else None, kp_est=est, kp_msg=how)
    ctx = ctxs[up["md5"]]
    if ctx["kp"] is None:
        st.caption(f"관절 찾기 안 됨 ({ctx['kp_msg']}). 분류는 그대로 할 수 있어요."
                   + (" `uv sync`로 ultralytics를 설치하면 관절 기능이 켜져요." if ctx["kp_msg"] == "ultralytics 미설치" else ""))
    return ctx


def ctx_caption(ctx):
    if ctx["mode"] == "dataset":
        r = ctx["row"]
        bits = [f"정답 **{cname(ctx['true_id'])}**"] + [f"{c} {r[c]}" for c in ("person_id", "clip_id", "camera", "frame_no")]
        return " · ".join(bits)
    return f"새 사진 ({ctx['img'].width}×{ctx['img'].height}로 축소) · 관절: {ctx['kp_src'] or '없음'}" \
        + (" (* = 주변 관절로 추정)" if ctx["kp_est"] else "")


# =============================================================================
# 8. 화면 공통
# =============================================================================
def style():
    st.markdown("""
<style>
.block-container {padding-top: 2.2rem;}
.mcard {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 12px 14px; margin-bottom: 8px;}
.mcard .t {font-size: 12px; opacity: .7;}
.mcard .v {font-size: 22px; font-weight: 700;}
.ok {color: #2A9D8F; font-weight: 700;} .ng {color: #E63946; font-weight: 700;}
.note {font-size: 12.5px; opacity: .75;}
</style>""", unsafe_allow_html=True)


def mcard(title, value, sub=""):
    st.markdown(f'<div class="mcard"><div class="t">{title}</div><div class="v">{value}</div>'
                f'<div class="note">{sub}</div></div>', unsafe_allow_html=True)


def need(ok, what):
    if not ok:
        st.warning(f"이 기능을 쓰려면 다음이 필요해요: {what}")
    return ok


def chosen_models():
    reg = model_registry()
    return [reg[k] for k in st.session_state.get("cmp", []) if k in reg]


def base_model():
    return model_registry().get(st.session_state.get("base"))


def show_plot(fig, h=None):
    if h:
        fig.update_layout(height=h)
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


# =============================================================================
# Page 1. 개요
# =============================================================================
def page_overview():
    D, reg = load_data(), model_registry()
    st.title("🏋️ 피트니스 운동 분류 — 개요")
    st.caption("RGB 이미지 한 장으로 12개 운동을 분류하는 ResNet18 모델의 예측 · 관절 · 전처리 반응 · Grad-CAM · 성능을 확인합니다.")
    if not need(D["meta"] is not None, f"데이터 폴더 `{DATA_DIR.name}`"):
        return
    meta = D["meta"]
    c = st.columns(4)
    with c[0]:
        mcard("전체 이미지", f"{len(meta):,}장", "정제 후 남은 사진 (384×216)")
    with c[1]:
        mcard("운동 클래스", f"{meta.target_id.nunique()}개")
    with c[2]:
        sp = meta.split.value_counts()
        mcard("Train / Val / Test", " / ".join(f"{sp.get(s, 0):,}" for s in ("train", "val", "test")),
              "사람·클립이 분할 간에 겹치지 않음")
    with c[3]:
        n_kp = sum(i in D["kps"] for i in meta.image_id)
        mcard("관절 좌표 있는 이미지", f"{n_kp:,}장", f"{n_kp / len(meta):.0%} · 분석에만 사용")

    st.subheader("최종 모델")
    if FINAL in reg:
        s = reg[FINAL]["summary"]
        c = st.columns(5)
        for col, (t, v, sub) in zip(c, [
                ("Val Macro F1", f"{s['val_macro_f1']:.4f}", f"최고 Epoch {s['best_epoch']}"),
                ("마지막 5 Epoch 평균", f"{s['val_macro_f1_last5']:.4f}", "학습 후반 안정성"),
                ("Val Accuracy", f"{s['val_accuracy']:.4f}", ""),
                ("과적합 격차", f"{s['overfit_gap']:.3f}", "Train F1(증강 없이 재평가) − Val F1"),
                ("바벨 로우 F1", f"{s.get('f1/바벨 로우', np.nan):.3f}", "가장 낮은 클래스")]):
            with col:
                mcard(t, v, sub)
        vt = RESULTS_DIR / "07_final_model_val_vs_test.csv"
        if vt.exists():
            st.markdown("**Val vs Test** (Test는 최종 모델로 1회만 평가 — 노트북 07)")
            st.dataframe(pd.read_csv(vt, encoding="utf-8-sig", index_col=0), width="stretch")
        st.caption("사람 크롭(여백 30%) → 320 패딩 + 약한 증강 · ResNet18 Full FT · Dropout 0.3 · EMA 0.999 + Mixup α0.4 · "
                   "20 Epoch · batch 32 · AdamW(fc 1e-3, backbone 1e-4, wd 1e-4) · Cosine · seed 42")
    else:
        st.info(f"최종 모델 결과가 없어요 (`models/{FINAL}.pt`, `results/runs/{FINAL}/`). 노트북 06을 먼저 실행하세요.")

    if px is None:
        st.error("plotly가 없어요. `uv add plotly` 후 다시 실행하세요.")
        return
    a, b = st.columns([3, 2])
    with a:
        cnt = meta.groupby(["target_id", "split"]).size().reset_index(name="n")
        cnt["운동"] = cnt.target_id.map(cname)
        show_plot(px.bar(cnt, x="n", y="운동", color="split", orientation="h", title="클래스별 이미지 수",
                         category_orders={"split": ["train", "val", "test"]}), 430)
    with b:
        st.markdown("**실험별 Val Macro F1 (상위 8개)**")
        tab = summary_table()
        if len(tab):
            st.dataframe(tab.sort_values("Val Macro F1", ascending=False).head(8)[["실험", "설명", "Val Macro F1", "과적합 격차"]]
                         .round(4), hide_index=True, width="stretch")
        else:
            st.info("결과가 있는 실험이 없어요.")

    st.subheader("클래스별 예시 (Train)")
    cols = st.columns(6)
    tr = meta[meta.split == "train"]
    for i in sorted(meta.target_id.unique()):
        r = tr[tr.target_id == i]
        if len(r):
            cols[i % 6].image(open_image(r.iloc[len(r) // 2].image_path), caption=cname(i), width="stretch")

    st.subheader("파이프라인")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF3FB", fontname="Malgun Gothic"];
 a [label="RGB 이미지\\n384×216"]; b [label="사람 박스 (Faster R-CNN)\\n+ 여백 30% 크롭"];
 c [label="비율 유지 Resize\\n+ 패딩 (320)"]; d [label="ImageNet 정규화"]; e [label="ResNet18\\n(EMA 가중치)"]; f [label="12개 운동 확률"];
 g [label="분석: 관절 · Grad-CAM\\n오분류 · 전처리 반응", fillcolor="#FFF4E0"];
 a -> b -> c -> d -> e -> f; f -> g; }""")


# =============================================================================
# Page 2. 운동 분류
# =============================================================================
def page_classify():
    st.title("🏷️ 운동 분류")
    models = chosen_models()
    if not need(models, "사이드바에서 비교할 모델을 1개 이상 선택"):
        return
    ctx = image_picker("cls")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx))
    left, right = st.columns([1, 1.4])
    left.image(ctx["img"], caption="원본 이미지", width="stretch")

    results = []
    for e in models:
        try:
            with st.spinner(f"{e['short']} 추론 중…"):
                results.append((e, run_model(e, ctx)))
        except Exception as ex:  # noqa: BLE001
            st.error(f"{e['label']} 추론 실패: {ex}")
    if not results:
        return

    with right:
        cols = st.columns(min(2, len(results)))
        for k, (e, r) in enumerate(results):
            p = r["prob"]
            top = p.argsort()[::-1][:3]
            unsure = p[top[0]] < UNSURE_TOP1 or p[top[0]] - p[top[1]] < UNSURE_GAP
            mark = ""
            if ctx["true_id"] is not None:
                mark = '<span class="ok">정답 ✔</span>' if top[0] == ctx["true_id"] else '<span class="ng">오답 ✘</span>'
            top3 = "<br>".join(f"{j + 1}. {cname(i)} — {p[i]:.1%}" for j, i in enumerate(top))
            warn = (f'<div class="note">⚠️ 판단 주의: 1등 확률 &lt; {UNSURE_TOP1} 또는 1·2등 차이 &lt; {UNSURE_GAP}</div>'
                    if unsure else "")
            with cols[k % len(cols)]:
                st.markdown(f'<div class="mcard"><div class="t">{e["short"]}</div>'
                            f'<div class="v">{cname(top[0])}</div><div>{p[top[0]]:.1%} {mark}</div>'
                            f'<div class="note" style="margin-top:6px">{top3}</div>{warn}'
                            f'<div class="note">추론 {r["ms"]:.1f} ms · {r["how"]}</div></div>', unsafe_allow_html=True)

    if px is not None:
        rows = [dict(모델=e["short"], 운동=cname(i), 확률=float(r["prob"][i])) for e, r in results for i in range(len(r["prob"]))]
        fig = px.bar(pd.DataFrame(rows), x="운동", y="확률", color="모델", barmode="group", title="12개 클래스 예측 확률")
        show_plot(fig, 380)
    with st.expander("모델별 실제 입력 이미지 (Val 전처리 후)", expanded=True):
        cols = st.columns(min(4, len(results)))
        for k, (e, r) in enumerate(results):
            cols[k % len(cols)].image(r["shown"], caption=f"{e['short']} · {e['desc']}", width="stretch")
    st.caption("Softmax 확률은 모델의 확신 정도이지 실제로 맞을 확률이 아니에요. '판단 주의' 기준은 임의로 정한 값이에요. "
               "추론 시간은 모델 순전파만 잰 값이고 첫 실행은 준비 때문에 느릴 수 있어요.")


# =============================================================================
# Page 3. 관절 (Skeleton)
# =============================================================================
def page_skeleton():
    st.title("🦴 관절 · Skeleton")
    ctx = image_picker("skel")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx))
    if ctx["kp"] is None:
        st.warning("이 이미지에는 관절 좌표가 없어요 (keypoints.csv에 없음, 또는 새 사진에서 관절 찾기 실패).")
        st.image(ctx["img"], width=600)
        return
    c1, c2, c3, c4 = st.columns([2.5, 1, 1, 1])
    parts = c1.multiselect("표시할 신체 부위", list(PART_JOINTS), default=list(PART_JOINTS), key="skel_parts")
    names = c2.toggle("관절 이름", value=False, key="skel_names")
    show_kp = c3.toggle("관절점", value=True, key="skel_kp")
    show_sk = c4.toggle("Skeleton", value=True, key="skel_sk")
    a, b = st.columns(2)
    a.image(ctx["img"], caption="원본", width="stretch")
    b.image(draw_pose(ctx["img"], ctx["kp"], parts, names, ctx["kp_est"], show_kp=show_kp, show_skel=show_sk),
            caption="관절 · Skeleton" + (" (빈 원 = 추정 관절)" if ctx["kp_est"] else ""), width="stretch")
    if ctx["mode"] == "dataset":
        st.caption("keypoints.csv의 좌표는 원래 영상 프레임(1920×1080) 좌표를 0.2배 해 384×216에 맞춘 추정값이에요 "
                   "(좌표 상태: resize_estimate_exif_unverified). 이미지와 어긋날 수 있어 눈으로 확인하세요.")

    ang = joint_angles(ctx["kp"])
    st.subheader("관절 각도 (2D)")
    cols = st.columns(5)
    for k, (n, v) in enumerate(ang.items()):
        with cols[k % 5]:
            mcard(n, "-" if np.isnan(v) else f"{v:.0f}°")
    st.caption("이미지 평면에 투영된 2D 각도예요. 실제 3D 관절 각도나 자세의 정확성을 뜻하지 않아요.")

    t1, t2 = st.columns(2)
    kp = ctx["kp"]
    tab = pd.DataFrame(dict(관절=[JOINT_KO[n] for n in JOINTS], 부위=[PART_OF[n] for n in JOINTS],
                            x=np.round(kp[:, 0], 1), y=np.round(kp[:, 1], 1),
                            출처=[("추정" if n in ctx["kp_est"] else ctx["kp_src"]) for n in JOINTS]))
    with t1:
        st.markdown("**관절 좌표**")
        st.dataframe(tab, hide_index=True, width="stretch", height=420)
    with t2:
        st.markdown("**신체 부위 간 거리** (몸통 길이로 나눈 값은 사람 크기 영향이 적음)")
        st.dataframe(distance_table(kp), hide_index=True, width="stretch")
        st.download_button("좌표 CSV 다운로드", tab.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"keypoints_{ctx['image_id'] or 'upload'}.csv")


# =============================================================================
# Page 4. 전처리 · 증강 실험
# =============================================================================
LAB_DEFAULT = dict(lab_region="사람 박스 (모델 기본 전처리)", lab_margin=0.3, lab_flip=False, lab_bright=1.0, lab_rot=0)


def _lab_reset():
    for k, v in LAB_DEFAULT.items():
        st.session_state[k] = v


def apply_ops(img, kp, flip, bright, rot):
    """좌우반전 → 회전 → 밝기. 관절 좌표에도 같은 기하 변환을 적용"""
    W, H = img.size
    out, k = img, None if kp is None else kp.copy()
    if flip:
        out = ImageOps.mirror(out)
        if k is not None:
            k[:, 0] = W - 1 - k[:, 0]
    if rot:
        out = out.rotate(rot, resample=Image.Resampling.BILINEAR, fillcolor=PAD_RGB)   # 반시계 방향, 중심 기준
        if k is not None:
            t = np.radians(rot)
            cx, cy = W / 2, H / 2
            dx, dy = k[:, 0] - cx, k[:, 1] - cy
            k = np.stack([cx + dx * np.cos(t) + dy * np.sin(t), cy - dx * np.sin(t) + dy * np.cos(t)], 1)
    if bright != 1.0:
        out = ImageEnhance.Brightness(out).enhance(bright)
    return out, k


def roi_region(kp, names, size, margin):
    """선택한 관절들을 감싸는 상자 + 여백"""
    if kp is None:
        return None
    pts = kp[[J[n] for n in names]]
    pts = pts[~np.isnan(pts).any(1)]
    if len(pts) < 2:
        return None
    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, MIN_BOX), max(y2 - y1, MIN_BOX)
    return crop_region(size, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), margin)


def page_lab():
    st.title("🧪 전처리 · 증강 실험")
    e = base_model()
    if not need(e is not None, "사이드바에서 기준 모델 선택"):
        return
    ctx = image_picker("lab")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx) + f" · 실험 모델: **{e['label']}**")
    for k, v in LAB_DEFAULT.items():
        st.session_state.setdefault(k, v)
    c = st.columns([1.8, 1.2, 0.8, 1.2, 1.2, 0.8])
    region = c[0].selectbox("크롭 영역", list(ROI_JOINTS), key="lab_region")
    margin = c[1].slider("여백", 0.0, 0.6, step=0.05, key="lab_margin")
    flip = c[2].toggle("좌우반전", key="lab_flip")
    bright = c[3].slider("밝기", 0.4, 1.6, step=0.05, key="lab_bright")
    rot = c[4].slider("회전(°)", -30, 30, step=1, key="lab_rot")
    c[5].button("초기화", on_click=_lab_reset, width="stretch")

    img2, kp2 = apply_ops(ctx["img"], ctx["kp"], flip, bright, rot)
    if ROI_JOINTS[region] is None:
        box, how = person_box(ctx)
        if flip or rot:   # 박스는 원본 기준이라 변환한 이미지에서 다시 검출
            with st.spinner("변환한 이미지에서 사람 다시 찾는 중…"):
                box, how = detect_person(img2), "Faster R-CNN 박스 (변환 이미지에서 재검출)"
        reg = crop_region(img2.size, box, margin)
        src_label = how
    else:
        reg = roi_region(kp2, ROI_JOINTS[region], img2.size, margin)
        src_label = f"관절 영역: {region}"
        if reg is None:
            st.warning("이 영역의 관절이 부족해 자를 수 없어요. 원본 전체로 실험합니다.")
            reg = (0, 0, img2.width, img2.height)
    x, shown, _ = prepare_input(e, img2, None, region=reg)
    crop = img2.crop(reg)

    cols = st.columns(5)
    cols[0].image(ctx["img"], caption="① 원본", width="stretch")
    cols[1].image(draw_pose(img2, kp2, est=ctx["kp_est"], width=600), caption="② 변환 + Skeleton", width="stretch")
    cols[2].image(draw_pose(img2, kp2, est=ctx["kp_est"], boxes=[(reg, "#E63946", "")], width=600, show_skel=False),
                  caption=f"③ 크롭 영역 ({src_label})", width="stretch")
    cols[3].image(crop, caption=f"④ 크롭 {crop.width}×{crop.height}", width="stretch")
    cols[4].image(shown, caption=f"⑤ {shown.width} 패딩 = 모델 입력", width="stretch")

    try:
        base = run_model(e, ctx)
        prob, _ = infer(e["name"], x)
    except Exception as ex:  # noqa: BLE001
        st.error(f"추론 실패: {ex}")
        return
    p0 = base["prob"]
    t0, t1 = int(p0.argmax()), int(prob.argmax())
    top3 = lambda p: " / ".join(f"{cname(i)} {p[i]:.0%}" for i in p.argsort()[::-1][:3])  # noqa: E731
    rows = [("예측 운동", cname(t0), cname(t1), "바뀜 ⚠️" if t0 != t1 else "같음"),
            ("1등 확률", f"{p0[t0]:.1%}", f"{prob[t1]:.1%}", f"{prob[t1] - p0[t0]:+.1%}"),
            (f"원래 1등({cname(t0)}) 확률", f"{p0[t0]:.1%}", f"{prob[t0]:.1%}", f"{prob[t0] - p0[t0]:+.1%}"),
            ("Top-3", top3(p0), top3(prob), "")]
    if ctx["true_id"] is not None:
        tid = ctx["true_id"]
        rows.append((f"정답({cname(tid)}) 확률", f"{p0[tid]:.1%}", f"{prob[tid]:.1%}", f"{prob[tid] - p0[tid]:+.1%}"))
    st.subheader("예측 비교")
    st.dataframe(pd.DataFrame(rows, columns=["항목", "원본 (모델 Val 전처리)", "실험 입력", "변화"]), hide_index=True, width="stretch")
    if px is not None:
        d = pd.DataFrame(dict(운동=[cname(i) for i in range(len(p0))] * 2, 확률=np.r_[p0, prob],
                              입력=["원본"] * len(p0) + ["실험"] * len(p0)))
        show_plot(px.bar(d, x="운동", y="확률", color="입력", barmode="group", title="원본 vs 실험 입력"), 320)
    st.caption(f"원본은 모델의 Val 전처리({e['desc']})를 썼어요. 실험 입력은 위에서 고른 변환·크롭 뒤 패딩·정규화를 거쳐요. "
               "부분 크롭처럼 학습 때 보지 않은 입력에 대한 결과는 '입력 변화에 따른 반응'이지 성능 평가가 아니에요.")


# =============================================================================
# Page 5. 관절 특징 분석
# =============================================================================
def page_features():
    st.title("📐 관절 특징 분석")
    D = load_data()
    if not need(bool(D["kps"]) and D["meta"] is not None, "keypoints.csv와 메타데이터") or \
            not need(px is not None, "plotly"):
        return
    ft = feature_table()
    ft["운동"] = ft.target_id.map(cname)
    c1, c2, c3 = st.columns([2.5, 1, 1.5])
    classes = c1.multiselect("비교할 운동", list(range(len(D["class_names"]))), default=[9, 7, 2], format_func=cname, key="ft_cls")
    split = c2.selectbox("분할", ["train", "val", "train+val"], key="ft_split")
    feat = c3.selectbox("특징", list(FEATURES), format_func=FEATURES.get, key="ft_feat")
    d = ft if split == "train+val" else ft[ft.split == split]
    d = d[d.target_id.isin(classes)] if classes else d
    if not len(d):
        st.warning("선택한 조건의 데이터가 없어요.")
        return
    kind = st.radio("그래프", ["Box", "Violin", "Histogram"], horizontal=True, key="ft_kind")
    if kind == "Box":
        fig = px.box(d, x="운동", y=feat, color="운동", points=False)
    elif kind == "Violin":
        fig = px.violin(d, x="운동", y=feat, color="운동", box=True)
    else:
        fig = px.histogram(d, x=feat, color="운동", barmode="overlay", opacity=0.55, nbins=40)
    fig.update_layout(title=FEATURES[feat], showlegend=kind == "Histogram")
    show_plot(fig, 420)

    a, b = st.columns(2)
    with a:
        fx = st.selectbox("Scatter X", list(FEATURES), index=4, format_func=FEATURES.get, key="ft_x")
        fy = st.selectbox("Scatter Y", list(FEATURES), index=0, format_func=FEATURES.get, key="ft_y")
        s = d.sample(min(len(d), 4000), random_state=0)
        show_plot(px.scatter(s, x=fx, y=fy, color="운동", opacity=0.5, hover_data=["image_id"],
                             labels={fx: FEATURES[fx], fy: FEATURES[fy]}), 420)
    with b:
        corr = d[list(FEATURES)].corr().round(2)
        corr.index = corr.columns = [FEATURES[c].split(" (")[0] for c in corr.columns]
        show_plot(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            title="특징 간 상관 (선택한 운동 전체)"), 460)

    st.markdown("**운동별 중앙값 (n = 관절이 있는 이미지 수)**")
    med = d.groupby("운동")[list(FEATURES)].median().round(2)
    med.columns = [FEATURES[c].split(" (")[0] for c in med.columns]
    med.insert(0, "n", d.groupby("운동").size())
    st.dataframe(med, width="stretch")

    st.subheader("맞힌 이미지 vs 틀린 이미지의 관절 특징 (Val)")
    e = base_model()
    pr = load_preds(e["name"]) if e else None
    if not need(pr is not None, "기준 모델의 results/runs/<실험>/val_predictions.csv"):
        return
    v = ft.merge(pr[["image_id", "pred_id", "correct"]], on="image_id")
    v = v[v.target_id.isin(classes)] if classes else v
    v["결과"] = np.where(v.correct, "맞힘", "틀림")
    show_plot(px.box(v, x="운동", y=feat, color="결과", title=f"{FEATURES[feat]} · {e['short']}",
                     category_orders={"결과": ["맞힘", "틀림"]}), 400)
    st.caption(f"틀린 이미지 {int((~v.correct).sum())}장 / 전체 {len(v)}장. 같은 클립의 프레임은 서로 독립이 아니고 Val은 사람이 "
               "3명뿐이라, 분포 차이를 일반화하거나 원인으로 단정하지 않아요. 각도는 2D 투영값이에요.")


# =============================================================================
# Page 6. Grad-CAM
# =============================================================================
def page_gradcam():
    st.title("🔥 Grad-CAM")
    models = chosen_models()
    if not need(models, "사이드바에서 비교할 모델 선택"):
        return
    ctx = image_picker("cam")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx))
    opts = ["예측 클래스"] + (["정답 클래스"] if ctx["true_id"] is not None else []) + ["직접 선택"]
    c1, c2, c3, c4 = st.columns([1.2, 1.5, 1, 1])
    target = c1.radio("Grad-CAM 대상", opts, horizontal=True, key="cam_target")
    manual = c2.selectbox("직접 선택 클래스", range(len(load_data()["class_names"])), format_func=cname,
                          key="cam_manual", disabled=target != "직접 선택")
    alpha = c3.slider("겹치기 투명도", 0.1, 0.9, 0.45, 0.05, key="cam_alpha")
    sk = c4.toggle("Skeleton·박스 겹치기", value=True, key="cam_sk")
    for e in models[:4]:
        try:
            r = run_model(e, ctx)
            cls = int(r["prob"].argmax()) if target == "예측 클래스" else ctx["true_id"] if target == "정답 클래스" else int(manual)
            cam = gradcam(e["name"], r["x"], cls)
        except Exception as ex:  # noqa: BLE001
            st.error(f"{e['label']} Grad-CAM 실패: {ex}")
            continue
        base = r["shown"]
        heat, over = heat_overlay(base, cam, alpha)
        pred = int(r["prob"].argmax())
        st.markdown(f"**{e['short']}** · 예측 {cname(pred)} ({r['prob'][pred]:.0%}) · Grad-CAM 대상: **{cname(cls)}**"
                    + (" · ✔" if ctx["true_id"] == pred else " · ✘" if ctx["true_id"] is not None else ""))
        cols = st.columns(4)
        cols[0].image(base, caption="모델 입력", width="stretch")
        cols[1].image(heat, caption="Heatmap", width="stretch")
        cols[2].image(over, caption="겹치기", width="stretch")
        if sk:
            kp_in = to_input_coords(ctx["kp"], r["geom"])
            box_in = None if r["box"] is None else tuple(to_input_coords([r["box"][:2], r["box"][2:]], r["geom"]).ravel())
            cols[3].image(draw_pose(over, kp_in, est=ctx["kp_est"], boxes=[(box_in, "#FFFFFF", "")], width=over.width * 2),
                          caption="겹치기 + Skeleton + 사람 박스", width="stretch")
    if len(models) > 4:
        st.caption("화면이 길어지지 않게 앞의 4개 모델만 보여 줘요.")
    st.caption("Grad-CAM은 마지막 합성곱 층(layer4)의 기울기로 모델이 반응한 영역을 보는 보조 시각화예요. 모델 판단의 원인을 "
               "증명하지는 않아요. 히트맵은 모델 입력(크롭·패딩된 이미지) 기준이에요.")


# =============================================================================
# Page 7. 오분류 사례
# =============================================================================
def page_errors():
    st.title("❌ 오분류 사례 (Val)")
    e = base_model()
    if not need(e is not None, "사이드바에서 기준 모델 선택"):
        return
    pr = load_preds(e["name"])
    if not need(pr is not None, f"results/runs/{e['name']}/val_predictions.csv"):
        return
    W = pr[~pr.correct]
    st.caption(f"기준 모델 **{e['label']}** · Val {len(pr):,}장 중 틀린 {len(W)}장")
    pairs = (W.groupby(["target_id", "pred_id"]).agg(장수=("image_id", "size"), 클립수=("clip_id", "nunique"),
                                                     평균확신도=("confidence", "mean")).reset_index()
             .sort_values("장수", ascending=False))
    pairs.insert(0, "조합 (정답 → 예측)", [f"{cname(a)} → {cname(b)}" for a, b in zip(pairs.target_id, pairs.pred_id)])
    a, b = st.columns([1.2, 1])
    a.markdown("**많이 틀린 조합**")
    a.dataframe(pairs.drop(columns=["target_id", "pred_id"]).round(3), hide_index=True, width="stretch", height=320)
    with b:
        by = st.radio("오류율 보기", ["카메라", "사람"], horizontal=True, key="err_by")
        col = "camera" if by == "카메라" else "person_id"
        g = pr.groupby(col).agg(이미지=("image_id", "size"), 오류율=("correct", lambda s: 1 - s.mean())).reset_index()
        st.dataframe(g.style.format({"오류율": "{:.1%}"}), hide_index=True, width="stretch")
        st.caption("Val은 사람 3명 · 클립 180개라 조건별 차이는 참고용이에요.")

    st.subheader("이미지 보기")
    opts = ["전체"] + pairs["조합 (정답 → 예측)"].tolist()
    pick = st.selectbox("조합", opts, key="err_pair")
    sub = W if pick == "전체" else W.merge(pairs[pairs["조합 (정답 → 예측)"] == pick][["target_id", "pred_id"]])
    order = st.radio("정렬", ["확신도 높은 순 (확신하며 틀림)", "확신도 낮은 순"], horizontal=True, key="err_order")
    sub = sub.sort_values("confidence", ascending=order.startswith("확신도 낮은"))
    n = st.slider("보여 줄 장수", 4, 40, 12, 4, key="err_n")
    meta = load_data()["meta"].set_index("image_id")
    show_input = st.toggle("모델 입력(크롭·패딩)으로 보기", value=True, key="err_input")
    cols = st.columns(4)
    sub = sub[sub.image_id.isin(meta.index)]   # 이미지 파일이 있는 것만
    for k, r in enumerate(sub.head(n).itertuples()):
        img = open_image(meta.loc[r.image_id, "image_path"])
        if show_input:
            box = load_data()["boxes"].get(r.image_id) if e["crop"] != "none" else None
            img = prepare_input(e, img, box)[1]
        cols[k % 4].image(img, caption=f"{cname(r.target_id)} → {cname(r.pred_id)} ({r.confidence:.0%}) · 카메라 {r.camera}",
                          width="stretch")


# =============================================================================
# Page 8. 모델 성능
# =============================================================================
def page_performance():
    st.title("📊 모델 성능")
    reg = model_registry()
    if not need(reg, "models/*.pt와 results/runs/*/summary.json (노트북 실행 결과)") or not need(px is not None, "plotly"):
        return
    tab = summary_table()
    st.markdown("**실험 결과표 (Val 1,426장 · 전체 이미지 1장 · seed 42)**")
    st.dataframe(tab.sort_values("Val Macro F1", ascending=False).round(4), hide_index=True, width="stretch", height=320)
    st.download_button("결과표 CSV", tab.to_csv(index=False).encode("utf-8-sig"), file_name="experiment_results.csv")
    st.caption("과적합 격차 = Train F1(저장한 가중치로 증강 없이 재평가) − Val F1. 0.05 미만 양호 · 0.05~0.10 경미 · 0.10 이상 과적합. "
               "seed 1개 결과라 최고 F1과 마지막 5 Epoch 평균이 같은 방향으로 0.02 넘게 차이 날 때만 '좋아짐/나빠짐'으로 봐요.")

    met = st.selectbox("그래프 지표", ["Val Macro F1", "마지막 5 평균", "과적합 격차", "학습 시간(분)"], key="perf_met")
    d = tab.sort_values(met)
    show_plot(px.bar(d, x=met, y="실험", orientation="h", color="단계", text=d[met].round(3), title=met), 70 + 28 * len(d))

    st.subheader("모델 상세")
    keys = list(reg)
    base = st.session_state.get("base")
    k = st.selectbox("모델", keys, index=keys.index(base) if base in keys else 0, format_func=lambda k: reg[k]["label"],
                     key="perf_model")
    e, s = reg[k], reg[k]["summary"]
    c = st.columns(4)
    for col, (t, v) in zip(c, [("Val Macro F1", s["val_macro_f1"]), ("Val Accuracy", s["val_accuracy"]),
                               ("Train F1 (재평가)", s.get("train_macro_f1_clean", np.nan)),
                               ("과적합 격차", s.get("overfit_gap", np.nan))]):
        with col:
            mcard(t, f"{v:.4f}")

    a, b = st.columns(2)
    h = load_history(k)
    with a:
        if h is not None:
            has_clean = "train_clean_loss" in h
            tl = "train_clean_loss" if has_clean else "train_loss"
            hl = h.melt("epoch", [tl, "val_loss"], var_name="곡선", value_name="loss")
            show_plot(px.line(hl, x="epoch", y="loss", color="곡선", markers=True, title="Loss"), 300)
            tf = "train_clean_macro_f1" if has_clean else "train_macro_f1"
            hf = h.melt("epoch", [c for c in (tf, "val_macro_f1", "val_macro_f1_raw") if c in h], var_name="곡선", value_name="Macro F1")
            fig = px.line(hf, x="epoch", y="Macro F1", color="곡선", markers=True, title="Macro F1")
            fig.add_vline(x=s["best_epoch"], line_dash="dot", annotation_text=f"최고 Epoch {s['best_epoch']}")
            show_plot(fig, 300)
            st.caption("train_clean_* = 매 Epoch 증강·Mixup 없이 다시 평가한 Train (같은 EMA 가중치). 이 열이 없는 실험은 학습 중 "
                       "기록(증강·Mixup 상태)이라 실제보다 낮게 나올 수 있어요. val_macro_f1_raw = EMA 없이 학습 중인 원래 모델.")
        else:
            st.info("history.csv가 없어요.")
    pr = load_preds(k)
    with b:
        if pr is not None:
            from sklearn.metrics import confusion_matrix
            n_cls = len(load_data()["class_names"])
            cm = confusion_matrix(pr.target_id, pr.pred_id, labels=list(range(n_cls)))
            norm = st.toggle("행 기준 비율 (Recall)", value=False, key="perf_norm")
            z = np.round(cm / cm.sum(1, keepdims=True).clip(min=1), 2) if norm else cm
            lab = [cname(i) for i in range(n_cls)]
            show_plot(px.imshow(z, x=lab, y=lab, text_auto=True, color_continuous_scale="Blues",
                                labels=dict(x="예측", y="정답"), title="혼동행렬 (Val)"), 620)
    names = load_data()["class_names"]
    per = pd.DataFrame({m: [s.get(f"{m}/{n}", np.nan) for n in names] for m in ("precision", "recall", "f1")},
                       index=[cname(i) for i in range(len(names))])
    if pr is not None:
        per["Val 장수"] = pr.groupby("target_id").size().reindex(range(len(names))).to_numpy()
    st.markdown("**클래스별 Precision / Recall / F1 (Val)**")
    st.dataframe(per.round(3), width="stretch")

    if k == FINAL:
        tp = RESULTS_DIR / "07_final_model_test_per_class.csv"
        if tp.exists():
            st.markdown("**Test 클래스별 결과** (최종 모델로 1회 평가 — 노트북 07)")
            st.dataframe(pd.read_csv(tp, encoding="utf-8-sig", index_col=0).round(3), width="stretch")
    _perf_timing()


def _perf_timing():
    st.subheader("추론 시간 측정")
    st.caption("비교 모델로 Val 20장을 실제로 추론해 1장당 시간을 재요 (저장된 사람 박스 사용 · 전처리 포함 / 모델 순전파만 따로).")
    if st.button("측정 시작", key="perf_time"):
        D = load_data()
        sample = D["meta"][D["meta"].split == "val"].sample(20, random_state=0)
        rows = []
        for m in chosen_models():
            tot, fw = [], []
            for r in sample.itertuples():
                t0 = time.perf_counter()
                img = open_image(r.image_path)
                x, _, _ = prepare_input(m, img, D["boxes"].get(r.image_id))
                _, ms = infer(m["name"], x)
                tot.append((time.perf_counter() - t0) * 1000)
                fw.append(ms)
            rows.append({"모델": m["label"], "전체 ms/장": np.mean(tot[2:]), "순전파 ms/장": np.mean(fw[2:])})
        st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")
        st.caption(f"장치: {get_device()} · 처음 2장은 준비 시간이라 제외했어요. 사람 검출 시간은 포함하지 않아요.")


# =============================================================================
# 9. 사이드바 · 시작
# =============================================================================
PAGES = {
    "1. 개요": page_overview,
    "2. 운동 분류": page_classify,
    "3. 관절 · Skeleton": page_skeleton,
    "4. 전처리 · 증강 실험": page_lab,
    "5. 관절 특징 분석": page_features,
    "6. Grad-CAM": page_gradcam,
    "7. 오분류 사례": page_errors,
    "8. 모델 성능": page_performance,
}


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def sidebar():
    D, reg = load_data(), model_registry()
    with st.sidebar:
        st.markdown("### 피트니스 운동 분류\n<span class='note'>ResNet18 · 12개 운동</span>", unsafe_allow_html=True)
        page = st.radio("페이지", list(PAGES), key="page", label_visibility="collapsed")
        st.divider()
        if reg:
            keys = list(reg)
            st.multiselect("비교할 모델", keys, default=[k for k in DEFAULT_COMPARE if k in reg] or keys[:1],
                           format_func=lambda k: reg[k]["label"], key="cmp", help="운동 분류 · Grad-CAM 페이지에서 나란히 비교")
            st.selectbox("기준 모델", keys, index=keys.index(FINAL) if FINAL in reg else 0,
                         format_func=lambda k: reg[k]["label"], key="base", help="전처리 실험 · 오답 필터 · 오분류 사례에 쓰는 모델")
        else:
            st.warning("가중치와 결과가 있는 모델이 없어요. 노트북을 먼저 실행하세요.")
        with st.expander("파일 상태"):
            ok = lambda b: "✅" if b else "❌"  # noqa: E731
            st.markdown(
                f"- {ok(D['meta'] is not None)} `{DATA_DIR.name}/`\n"
                f"- {ok(bool(D['kps']))} keypoints.csv\n"
                f"- {ok(bool(D['boxes']))} results/person_boxes.csv\n"
                f"- 가중치·결과 있는 실험: {len(reg)}개 ({ok(FINAL in reg)} 최종 모델)\n"
                f"- {ok(px is not None)} plotly · {ok(_has('ultralytics'))} ultralytics")
            for m in D["msgs"]:
                st.caption("• " + m)
            try:
                import torch
                dev = get_device()
                st.caption(f"장치: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
            except Exception as ex:  # noqa: BLE001
                st.caption(f"torch 불러오기 실패: {ex}")
    return page


def main():
    st.set_page_config(page_title="피트니스 운동 분류", page_icon="🏋️", layout="wide")
    style()
    page = sidebar()
    PAGES[page]()


if __name__ == "__main__":
    main()
