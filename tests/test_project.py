from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_project_files_exist():
    expected = [
        "README.md",
        "MODEL_CARD.md",
        "REPORT.md",
        "LICENSE",
        ".gitignore",
        "requirements.txt",
        "requirements_dev.txt",
        "data.py",
        "model.py",
        "train.py",
        "eda.py",
        "predict.py",
        "app.py",
        ".github/workflows/tests.yml",
    ]
    missing = [name for name in expected if not (ROOT / name).exists()]
    assert not missing, missing


def test_requirements_are_pinned():
    for name in ["requirements.txt", "requirements_dev.txt"]:
        lines = [
            line.strip()
            for line in (ROOT / name).read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        assert lines, name
        assert all("==" in line for line in lines), name
