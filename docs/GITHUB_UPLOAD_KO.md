# GitHub 업로드 안내

이 패키지는 기존 저장소 **[paperlyj/BERTopic_Veterinary-science](https://github.com/paperlyj/BERTopic_Veterinary-science)** 안에 `34_journals/` 폴더로 추가하는 구성입니다. 기존 분석 파일을 덮어쓸 필요가 없습니다.

## 1. 압축 해제 후 확인

압축을 풀고 다음 파일이 들어 있는 `34_journals` 폴더를 확인하세요.

- `README.md`: 연구 개요·설치·실행 안내
- `notebooks/KMJ_Topic.ipynb`: 공개용으로 정리한 노트북
- `scripts/KMJ_Topic.py`: 같은 분석의 Python 코드
- `requirements.txt`, `requirements-optional.txt`: 설치 목록
- `project_config.py`: 입력·출력 경로 설정
- `data/selected_journals.csv`, `data/input_columns.csv`: 저널 목록·입력 형식
- `reference_outputs/`: 기존 노트북 출력에서 추출한 집계 결과
- `docs/`, `environment/`, `provenance/`: 방법·재현성·출처 기록
- `.gitignore`: 원자료·모델·실행 출력 등의 추적 제외 규칙

원자료 CSV, 논문 초록 데이터, 학습 모델, 임베딩 배열은 포함하지 않았습니다. 노트북의 개인 PC 경로와 실행 출력은 정리했으며, E3 오류 복구 코드는 본 분석 셀에 통합했습니다.

## 2. GitHub 웹에서 올리기

1. 위 저장소를 열고 **Add file → Upload files**를 선택합니다.
2. 압축파일 자체가 아니라, 압축을 푼 **`34_journals` 폴더**를 업로드 영역에 넣습니다.
3. 업로드 목록에서 경로가 `34_journals/README.md`, `34_journals/notebooks/KMJ_Topic.ipynb`처럼 표시되는지 확인합니다.
4. 폴더를 포함한 업로드가 브라우저에서 지원되지 않으면 GitHub Desktop 또는 아래 Git 명령을 사용합니다.
5. 커밋 메시지는 예를 들어 `Add 34-journal bibliometric and BERTopic analysis`로 작성합니다.

웹 업로드에서는 `.gitignore`가 파일 선택을 대신 막아 주지 않습니다. `data/raw/` 안의 실제 CSV나 실행 후 생성된 `outputs/` 파일을 함께 선택하지 않도록 확인하세요. 파일 탐색기에서 숨김 파일이 보이지 않는 경우에도 `.gitignore`가 패키지 안에 포함되어 있는지 확인하면 됩니다.

## 3. Git으로 올리는 경우

이미 저장소를 내려받았다면 그 로컬 저장소 안에 `34_journals` 폴더를 복사합니다. 저장소 루트에서 다음을 실행합니다.

```bash
git status
git add 34_journals
git diff --cached --stat
git commit -m "Add 34-journal bibliometric and BERTopic analysis"
git push
```

`git diff --cached --stat`에 원자료나 대용량 모델 파일이 포함되지 않았는지 확인한 뒤 커밋합니다. 이 안내문에 명령이 들어 있다는 것과 실제 업로드가 완료됐다는 것은 다릅니다. 패키지 제작 과정에서는 원격 저장소에 push하지 않았습니다.

## 4. 연구자가 실행할 때

자세한 설치 방법은 [README.md](../README.md)에 있습니다. 핵심 순서는 다음과 같습니다.

1. CUDA 사용이 가능한 PyTorch 환경을 준비합니다.
2. `requirements.txt`의 패키지를 설치합니다.
3. Scopus 원자료 CSV를 `34_journals/data/raw/`에 넣거나 `VET_RAW_DIR`로 위치를 지정합니다.
4. `python scripts/check_environment.py --check-data`를 실행합니다.
5. Jupyter에서 `notebooks/KMJ_Topic.ipynb`를 열고 처음부터 순서대로 실행합니다.

기본 결과 저장 위치는 `outputs/`입니다. Windows에서 경로가 너무 길어지면 PowerShell에서 다음처럼 짧은 경로를 지정할 수 있습니다.

```powershell
$env:VET_RAW_DIR = "D:\vet_scopus"
$env:VET_OUTPUT_DIR = "D:\vet_outputs"
```

Figure는 화면에만 표시하고 이미지 파일로 저장하지 않도록 유지했습니다. 수치 결과와 모델 캐시는 분석 실행 시 저장됩니다.

## 5. 공개할 때 알아둘 점

- `reference_outputs/`는 **기존 노트북에 저장되어 있던 집계 출력**을 추출한 자료입니다. 이번 패키지 제작 중 전체 분석을 다시 수행한 결과가 아니며, 표시되어 있던 자릿수만 보존됩니다.
- 전체 GPU 분석은 패키지 제작 과정에서 재실행하지 않았습니다. 설치 환경과 원자료가 준비된 연구자 PC에서 실행해야 합니다.
- 기존 77개 토픽의 이름은 해당 모델에 대응합니다. 새 자료로 다시 학습하면 토픽 ID와 의미가 달라질 수 있으므로 그대로 적용하지 말고 검토해야 합니다.
- 원본 노트북의 의미 라벨 검토 상태는 전문가 확인 대기로 기록되어 있습니다.
- 새 라이선스나 논문 DOI를 임의로 넣지 않았습니다. 기존 저장소의 라이선스·인용 정보를 확인하고, 논문이 확정되면 정식 서지사항을 추가하면 됩니다.

기존 저장소의 루트 README에는 다음 링크를 추가하면 새 분석으로 바로 이동할 수 있습니다.

```markdown
## Updated 34-journal analysis

The expanded 2010–2025 analysis is available in [34_journals](34_journals/README.md).
```
