set -e

# Activate virtual environment
source .venv/bin/activate

# Clean previous builds
rm -rf build
rm -rf dist/BrainViewer
rm -f BrainViewer.spec

# Build with PyInstaller
if [ -f BrainViewer.spec ]; then
    python -m PyInstaller BrainViewer.spec
else
    pyinstaller \
        --name BrainViewer \
        --windowed \
        --onedir \
        --paths src \
        --add-data "src/resources:resources" \
        src/main.py
fi

echo "Build complete."
