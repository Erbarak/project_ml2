.PHONY: all stage1 stage2 stage3 stage4 report full-report notebook test lint docker run rollback
all: stage1 stage2 stage3 stage4 report
stage1: ; python scripts/run_stage1.py
stage2: ; python scripts/run_stage2.py
stage3: ; python scripts/run_stage3.py
stage4: ; python scripts/run_stage4.py
report: ; python scripts/make_report.py
full-report: ; python scripts/make_eda_figures.py && python scripts/make_full_report.py
notebook: ; jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/walkthrough.ipynb
test: ; pytest
lint: ; ruff check .
docker: ; docker build -t hidden-districts:latest .
run: ; docker run --rm -p 8000:8000 hidden-districts:latest
# make rollback TAG=model-v1  -> restore the serving model of a tagged release
rollback: ; git checkout $(TAG) -- models/mobility_clusters.joblib && docker build -t hidden-districts:$(TAG) .
