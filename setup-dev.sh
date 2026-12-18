#!/bin/bash
# Development setup script for ome-zarr-io

set -e

echo "Setting up ome-zarr-io development environment..."

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is required but not installed."
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install package in development mode with dev dependencies
echo "Installing package in development mode..."
pip install -e ".[dev]"

# Install pre-commit hooks
echo "Installing pre-commit hooks..."
pre-commit install

# Skip pure formatting commits in local `git blame` (GitHub does this already)
git config blame.ignoreRevsFile .git-blame-ignore-revs

echo "Development environment setup complete!"
echo "To activate the environment, run: source venv/bin/activate"
