# NeuralMind-AI

NeuralMind-AI is a self-contained local AI platform with a cybersecurity-focused web interface.
The backend runs a custom inference model entirely in Python, and the frontend provides a secure monitoring dashboard for threat analysis, feedback, persistence, and model control.

## What’s Included

- **Backend:** Flask API server with adaptive AI logic
- **Model:** Custom NeuralMind engine, privacy-preserving inference
- **Database:** Local SQLite logging of interactions and feedback
- **Frontend:** Advanced cybersecurity UI with risk dashboards, chat, and learning controls
- **Tests:** Backend test suite ensures behavior and no runtime errors

## Repository Structure

```
NeuralMind-AI/
├── backend/
│   ├── app.py
│   ├── neural_mind.py
│   ├── requirements.txt
│   ├── tests.py
│   └── data/             # interaction database is created automatically
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── package.json
├── models/               # generated model snapshots
├── .gitignore
├── README.md
└── SETUP.md
```

## Quick Start

### 1. Install Python dependencies

```bash
cd /workspaces/NeuralMind-AI/backend
pip install -r requirements.txt
```

### 2. Run backend tests

```bash
python tests.py
```

Expected: `10 Passed | 0 Failed`

### 3. Start backend server

```bash
python app.py
```

The backend listens at `http://localhost:5000`

### 4. Start frontend UI

```bash
cd /workspaces/NeuralMind-AI/frontend
npm install
npm start
```

Then open `http://localhost:3000`

## Usage

### Secure chat and threat analysis
- Enter prompts in the chat box
- NeuralMind responds with security-aware analysis
- Provide feedback with 👍 or 👎
- Save the model state using the top bar button
- View live analytics and activity history

### API Endpoints
- `GET /api/health`
- `POST /api/generate`
- `POST /api/learn`
- `GET /api/stats`
- `GET /api/interactions`
- `POST /api/save`
- `POST /api/load`
- `GET /api/info`

### Example curl request

```bash
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Analyze ransomware risk for our network."}'
```

## Frontend

The frontend is a static dashboard with:
- Secure prompt entry
- Live response rendering
- Feedback capture
- Threat pulse, learning confidence, token usage bars
- Recent interaction history

## Notes

- The backend logs interactions in `backend/data/interactions.db`.
- The model snapshot is saved to `models/neural_mind_model.json`.
- The interface communicates with the backend over CORS; both servers may run separately.

## License

MIT
