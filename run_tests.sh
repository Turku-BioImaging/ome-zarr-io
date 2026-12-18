#!/bin/bash
# Test runner script for ome-zarr-io

set -e

echo "OME-Zarr Writer Test Suite"
echo "========================="

# Function to run a command and show result
run_command() {
    echo "Running: $1"
    echo "----------------------------------------"
    if eval "$1"; then
        echo "✓ PASSED"
    else
        echo "✗ FAILED"
        exit 1
    fi
    echo ""
}

# Parse command line arguments
case "${1:-test}" in
    "test"|"")
        echo "Running basic tests..."
        run_command "pytest tests/ -v"
        ;;
    "cov"|"coverage")
        echo "Running tests with coverage..."
        run_command "pytest tests/ --cov=src/ome_zarr_io --cov-report=term-missing"
        ;;
    "fast")
        echo "Running fast tests only (excluding slow tests)..."
        run_command "pytest tests/ -v -m 'not slow'"
        ;;
    "lint")
        echo "Running linting checks..."
        if command -v ruff &> /dev/null; then
            run_command "ruff check src/ tests/"
        else
            echo "ruff not found, skipping..."
        fi
        if command -v mypy &> /dev/null; then
            run_command "mypy src/"
        else
            echo "mypy not found, skipping..."
        fi
        ;;
    "format")
        echo "Formatting code..."
        if command -v black &> /dev/null; then
            run_command "black src/ tests/"
        else
            echo "black not found, skipping..."
        fi
        ;;
    "all")
        echo "Running every check..."
        run_command "black --check src/ tests/"
        run_command "ruff check src/ tests/"
        run_command "mypy src/"
        run_command "pytest tests/ --cov=src/ome_zarr_io --cov-report=term-missing"
        ;;
    "help")
        echo "Usage: $0 [command]"
        echo ""
        echo "Commands:"
        echo "  test, (default)  - Run basic tests"
        echo "  cov, coverage    - Run tests with coverage"
        echo "  fast            - Run fast tests only (excluding slow tests)"
        echo "  lint            - Run linting checks"
        echo "  format          - Format code with black"
        echo "  all             - Run format check, lint, type check and tests with coverage"
        echo "  help            - Show this help"
        ;;
    *)
        echo "Unknown command: $1"
        echo "Run '$0 help' for usage information"
        exit 1
        ;;
esac

echo "All tests completed successfully! ✓"
