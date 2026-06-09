"""Flask API Server for NeuralMind-AI"""
from flask import Flask, request, jsonify
from flask_cors import CORS
from neural_mind import NeuralMind
import sqlite3
import os
from datetime import datetime
from time import time

app = Flask(__name__)
CORS(app)

model = NeuralMind(vocab_size=10000, embedding_dim=512)
DB_PATH = 'data/interactions.db'
MODEL_PATH = 'models/neural_mind_model.json'
start_time = time()

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS interactions
                 (id INTEGER PRIMARY KEY, prompt TEXT, response TEXT,
                  feedback REAL, user_id TEXT, timestamp TEXT)''')
    conn.commit()
    conn.close()


init_db()

if os.path.exists(MODEL_PATH):
    model.load_model(MODEL_PATH)


@app.route('/api/health', methods=['GET'])
def health():
    uptime = int(time() - start_time)
    return jsonify({
        'status': 'healthy',
        'version': model.model_version,
        'uptime_seconds': uptime,
        'stored_interactions': len(model.interactions),
        'chroma_enabled': getattr(model, 'chroma_enabled', False)
    })


@app.route('/api/generate', methods=['POST'])
def generate():
    try:
        data = request.json or {}
        prompt = data.get('prompt', '').strip()
        max_tokens = int(data.get('max_tokens', 256))
        temperature = float(data.get('temperature', 0.7))
        user_id = data.get('user_id', 'anonymous')

        if not prompt:
            return jsonify({'error': 'Prompt required'}), 400

        response = model.generate(prompt, max_tokens=max_tokens, temperature=temperature)

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO interactions
                     (prompt, response, user_id, timestamp)
                     VALUES (?, ?, ?, ?)''',
                  (prompt, response, user_id, datetime.now().isoformat()))
        conn.commit()
        interaction_id = c.lastrowid
        conn.close()

        return jsonify({
            'success': True,
            'interaction_id': interaction_id,
            'prompt': prompt,
            'response': response,
            'model_stats': model.get_stats()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/learn', methods=['POST'])
def learn():
    try:
        data = request.json or {}
        interaction_id = data.get('interaction_id')
        feedback = float(data.get('feedback', 0.75))
        prompt = data.get('prompt', '').strip()
        response = data.get('response', '').strip()

        if not prompt or not response:
            return jsonify({'error': 'Prompt and response required for learning'}), 400

        model.learn(prompt, response, feedback)

        if interaction_id:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('UPDATE interactions SET feedback = ? WHERE id = ?',
                      (feedback, interaction_id))
            conn.commit()
            conn.close()

        return jsonify({'success': True, 'message': 'Learning recorded'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def stats():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM interactions')
        total = c.fetchone()[0]
        c.execute('SELECT AVG(feedback) FROM interactions WHERE feedback IS NOT NULL')
        avg = c.fetchone()[0] or 0.0
        conn.close()

        return jsonify({
            'model_stats': model.get_stats(),
            'database_stats': {
                'total_interactions': int(total),
                'average_feedback': round(float(avg), 2)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/interactions', methods=['GET'])
def interactions():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT id, prompt, response, feedback, user_id, timestamp '
                  'FROM interactions ORDER BY id DESC LIMIT 50')
        rows = c.fetchall()
        conn.close()

        history = [
            {
                'id': row[0],
                'prompt': row[1],
                'response': row[2],
                'feedback': row[3],
                'user_id': row[4],
                'timestamp': row[5]
            }
            for row in rows
        ]
        return jsonify({'interactions': history})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/save', methods=['POST'])
def save_model():
    try:
        model.save_model(MODEL_PATH)
        return jsonify({'success': True, 'message': 'Model saved', 'path': MODEL_PATH})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/load', methods=['POST'])
def load_model():
    try:
        if not os.path.exists(MODEL_PATH):
            return jsonify({'error': 'Model file not found'}), 404
        model.load_model(MODEL_PATH)
        return jsonify({'success': True, 'message': 'Model loaded from disk'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/import-seeds', methods=['POST'])
def import_seed_data():
    try:
        model._load_seed_data()
        imported = model._import_seed_data_to_chroma() if getattr(model, 'chroma_enabled', False) else 0
        return jsonify({
            'success': True,
            'message': 'Seed data loaded and imported to ChromaDB',
            'imported_count': imported
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/info', methods=['GET'])
def info():
    return jsonify({
        'name': 'NeuralMind-AI',
        'version': model.model_version,
        'author': 'alphawebsolutions3855-cpu',
        'capabilities': ['Text Generation', 'Continuous Learning', 'Security Intelligence', 'Offline Mode']
    })


if __name__ == '__main__':
    print('\n🚀 NeuralMind-AI Backend Server\n')
    app.run(host='0.0.0.0', port=5000, debug=True)
