# NeuralMind-AI Setup Guide

## Prerequisites

- Python 3.8+
- Node.js 14+ (for frontend static server)
- pip installed

## Backend Setup

```bash
cd /workspaces/NeuralMind-AI/backend
pip install -r requirements.txt
python tests.py
```

## Start Backend

```bash
cd /workspaces/NeuralMind-AI/backend
python app.py
```

## Frontend Setup

```bash
cd /workspaces/NeuralMind-AI/frontend
npm install
npm start
```

Open `http://localhost:3000` in your browser.

## Running the Full System

1. Start the backend: `python backend/app.py`
2. Start the frontend: `cd frontend && npm start`
3. Use the UI to send prompts and review analytics

## Testing

Run the built-in backend tests:

```bash
cd /workspaces/NeuralMind-AI/backend
python tests.py
```

## Save and Load Model

- Save: `POST http://localhost:5000/api/save`
- Load: `POST http://localhost:5000/api/load`

## Notes

- The frontend uses `http://localhost:5000` as the API base.
- Data and saved models are stored locally.
