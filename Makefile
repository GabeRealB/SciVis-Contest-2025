# Makefile for launching the tool and installing dependencies

.PHONY: all run install help

# Path to code
CODE_PATH=project/code

all: run

run:
	@echo "Launching the tool from $(CODE_PATH)/app.py ..."
	@cd $(CODE_PATH) && python app.py

install:
	@echo "Installing requirements from requirements.txt ..."
	pip install -r requirements.txt

help:
	@echo "Usage:"
	@echo "  make           - Launches the tool (runs python app.py from project/code)"
	@echo "  make install   - Install dependencies from requirements.txt"
	@echo ""
	@echo "Manual usage:"
	@echo "  cd $(CODE_PATH) && python app.py"
	@echo ""
	@echo "If you have not yet installed the Python dependencies, first run:"
	@echo "  make install"
