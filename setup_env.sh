# elem2design 실행 환경 한 번에 설정.
#
#   source setup_env.sh            # 기본: upstream 원본 렌더러 동작 (추론/평가용)
#   source setup_env.sh curation   # + OPENCOLE_EXTRA_FONTS=1  (tight bbox / curation 재현)
#   source setup_env.sh faithful   # + opacity 까지 (crello 원본에 가장 가까운 시각화)
#
# 반드시 `source` 로 실행할 것 (conda activate 가 현재 셸에 남아야 함).
# wandb 자격증명은 ~/.netrc 가 처리한다 — API 키를 이 파일에 넣지 말 것.

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "ERROR: 이 파일은 source 해야 합니다:  source ${0}" >&2
    exit 1
fi

E2D_REPO="/home/cvlab19/project/jaeho/elem2design"
E2D_PROFILE="${1:-original}"

# ---------------------------------------------------------------- conda: e2d
__e2d_conda_base="/home/cvlab19/anaconda3"
if [ -f "$__e2d_conda_base/etc/profile.d/conda.sh" ]; then
    . "$__e2d_conda_base/etc/profile.d/conda.sh"
    conda activate e2d || echo "[e2d] WARN: conda activate e2d 실패" >&2
else
    echo "[e2d] WARN: conda.sh 를 찾지 못함 ($__e2d_conda_base)" >&2
fi
unset __e2d_conda_base

# ---------------------------------------------------------------- HuggingFace 캐시
# /data2/jaeho/huggingface 사본은 깨져 있다(모델 스냅샷 없음). 정상 사본은 /data.
# 체크포인트 adapter_config.json 에 박힌 옛 /data2 경로도 infer.py 가 이 HF_HOME 으로 자동 복구한다.
export HF_HOME=/data/jaeho/huggingface

# 오프라인 기본값: 재다운로드가 캐시를 깨뜨린 적이 있어 보호한다. 새로 받아야 하면 E2D_ONLINE=1.
if [ "${E2D_ONLINE:-0}" = "1" ]; then
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
else
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

# ---------------------------------------------------------------- python
# LLaVA(e2d)는 PYTHONNOUSERSITE 를 설정하면 안 된다 (~/.local 의 filelock 이 필요).
# Qwen 쪽(jaeho_qwen)만 =1 이 필요하다. 스탠딩 export 가 남아있을 수 있으니 명시적으로 해제.
unset PYTHONNOUSERSITE

# `python llava/infer/infer.py` 처럼 스크립트로 실행하면 sys.path[0] 이 cwd 가 아니라 스크립트 디렉터리
# (llava/infer)라서 `import crello` 가 실패한다. dataset/src 를 명시적으로 얹는다.
case ":${PYTHONPATH}:" in
    *":$E2D_REPO/dataset/src:"*) ;;
    *) export PYTHONPATH="$E2D_REPO/dataset/src${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# ---------------------------------------------------------------- wandb
# 로그인 정보는 ~/.netrc (machine api.wandb.ai). 키는 여기에 두지 않는다.
export WANDB_PROJECT="${WANDB_PROJECT:-elem2design}"
# 추론만 돌려서 run 을 남기고 싶지 않으면:  export WANDB_MODE=disabled

# ---------------------------------------------------------------- 렌더러 플래그
# wrap-to-fit 은 이제 렌더러 기본값(ON)이다 — 큐레이션 데이터가 그걸 전제로 만들어졌기 때문.
# EXTRA_FONTS / APPLY_OPACITY 는 렌더러 기본 OFF 이고 프로파일에서 켠다. 자세한 내용: RENDERER.md
unset OPENCOLE_EXTRA_FONTS OPENCOLE_APPLY_OPACITY OPENCOLE_WRAP_TEXT
case "$E2D_PROFILE" in
    original|infer)
        # 큐레이션 이전에 학습된 체크포인트는 wrap 안 된 렌더를 봤다 → 명시적으로 끈다
        export OPENCOLE_WRAP_TEXT=0
        ;;
    curated)
        # 새 데이터(*_curated_final.json + crello_images_revised)로 학습/추론
        export OPENCOLE_EXTRA_FONTS=1
        # opacity 는 crello 원본에 충실하게 ON. 학습 캔버스는 OFF 로 렌더됐으니 RENDERER.md 참고
        export OPENCOLE_APPLY_OPACITY=1
        ;;
    curation)
        export OPENCOLE_EXTRA_FONTS=1
        ;;
    faithful)
        export OPENCOLE_EXTRA_FONTS=1
        export OPENCOLE_APPLY_OPACITY=1
        ;;
    *)
        echo "[e2d] WARN: 알 수 없는 profile '$E2D_PROFILE' (original|curated|curation|faithful)" >&2
        ;;
esac

# ---------------------------------------------------------------- 자주 쓰는 경로
export E2D_REPO
export IMAGES=/data/jaeho/layout/crello_images
# 큐레이션본 최종 렌더 (layer_4.png). /data 가 꽉 차서 실제 /data2 로 옮겼다.
export IMAGES_REVISED=/data2/jaeho/crello_images_revised
export JSON_DIR="$E2D_REPO/dataset/dataset/json"

# ---------------------------------------------------------------- 요약
echo "[e2d] profile   : $E2D_PROFILE"
echo "[e2d] python    : $(command -v python)"
echo "[e2d] HF_HOME   : $HF_HOME   (offline=${HF_HUB_OFFLINE:-0})"
echo "[e2d] renderer  : WRAP_TEXT=$( [ "${OPENCOLE_WRAP_TEXT:-1}" = "0" ] && echo off || echo ON )  EXTRA_FONTS=${OPENCOLE_EXTRA_FONTS:-off}  APPLY_OPACITY=${OPENCOLE_APPLY_OPACITY:-off}"
echo "[e2d] wandb     : project=$WANDB_PROJECT  mode=${WANDB_MODE:-online}  creds=$( [ -f "$HOME/.netrc" ] && echo '~/.netrc ok' || echo 'MISSING' )"
echo "[e2d] IMAGES    : $IMAGES"
echo "[e2d] REVISED   : $IMAGES_REVISED"
