"""Core Neural Network Model - NeuralMind AI"""
import json
import os
import random
import re
import math
from datetime import datetime

class NeuralMind:
    """Main AI Model Class - Custom inference and adaptive learning."""

    SECURITY_KB = {
        'malware': 'Detected malware intelligence. Run a full endpoint scan, isolate the affected system, and update your signatures.',
        'phishing': 'Phishing analysis engaged. Verify sender addresses, block suspicious URLs, and train users to avoid credential theft.',
        'ransomware': 'Ransomware alert: preserve backups, remove lateral movement, and contain the attack immediately.',
        'vulnerability': 'Vulnerability detected. Patch, audit access controls, and monitor for exploit activity.',
        'breach': 'Breach detected. Activate incident response, preserve evidence, and rotate credentials.',
        'firewall': 'Firewall tuning recommended. Validate rules, inspect blocked traffic, and guard against port scanning.'
    }

    def __init__(self, vocab_size=10000, embedding_dim=512):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embeddings = [self._random_vector() for _ in range(vocab_size)]
        self.interactions = []
        self.learning_history = []
        self.model_version = '1.0.0'
        self.token_map = {'<START>': 1, '<END>': 2}
        self.reverse_token_map = {1: '<START>', 2: '<END>'}
        self.next_token_id = 3
        self.max_seq_len = 64

    def _random_vector(self):
        return [random.gauss(0, 0.01) for _ in range(self.embedding_dim)]

    def generate(self, prompt, max_tokens=256, temperature=0.7):
        prompt = prompt.strip()
        if not prompt:
            return 'No prompt received. Please provide a query or security request.'

        security_response = self._detect_security_intent(prompt)
        if security_response:
            self._log_interaction(prompt, security_response)
            return security_response

        tokens = self.tokenize(prompt)
        generated = []

        for _ in range(min(max_tokens, self.max_seq_len)):
            logits = self.forward(tokens + generated)[-1]
            scaled_logits = [value / max(float(temperature), 0.05) for value in logits]
            probs = self._softmax(scaled_logits)
            next_token = self._sample_token(probs)
            if next_token == 2:
                break
            generated.append(next_token)

        response = self.detokenize(generated)
        self._log_interaction(prompt, response)
        return response

    def tokenize(self, text):
        normalized = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        words = [word for word in normalized.split() if word]
        tokens = [1]
        for word in words:
            if word not in self.token_map:
                if self.next_token_id >= self.vocab_size:
                    self.next_token_id = 3
                self.token_map[word] = self.next_token_id
                self.reverse_token_map[self.next_token_id] = word
                self.next_token_id += 1
            tokens.append(self.token_map[word])
        tokens.append(2)
        return tokens

    def detokenize(self, tokens):
        words = [self.reverse_token_map.get(token, f'word{token}') for token in tokens if token not in (1, 2)]
        if not words:
            return 'The system is ready for the next secure prompt.'
        sentence = ' '.join(words)
        return sentence[:1].upper() + sentence[1:] + '.'

    def forward(self, tokens):
        sequence = [self.embeddings[token] for token in tokens]
        context = [sum(col) / len(sequence) for col in zip(*sequence)]
        logits = [self._dot(vector, context) for vector in self.embeddings]
        return [logits for _ in range(len(tokens))]

    def _softmax(self, values):
        max_val = max(values)
        exps = [math.exp(value - max_val) for value in values]
        total = sum(exps)
        return [value / total for value in exps]

    def _sample_token(self, probs):
        r = random.random()
        cumulative = 0.0
        for idx, prob in enumerate(probs):
            cumulative += prob
            if r <= cumulative:
                return idx
        return len(probs) - 1

    def _dot(self, a, b):
        return sum(x * y for x, y in zip(a, b))

    def _detect_security_intent(self, prompt):
        prompt_lower = prompt.lower()
        for keyword, response in self.SECURITY_KB.items():
            if keyword in prompt_lower:
                return f'{response} Maintain strict segmentation, patch management, and active monitoring to stay protected.'
        return None

    def _log_interaction(self, prompt, response):
        self.interactions.append({
            'prompt': prompt,
            'response': response,
            'timestamp': datetime.now().isoformat()
        })

    def learn(self, prompt, response, feedback=0.75):
        entry = {
            'prompt': prompt,
            'response': response,
            'feedback': float(feedback),
            'timestamp': datetime.now().isoformat()
        }
        self.learning_history.append(entry)

        if feedback > 0.7:
            tokens = self.tokenize(prompt)
            for token_id in tokens:
                if 0 <= token_id < self.vocab_size:
                    self.embeddings[token_id] = [value + 0.002 * random.gauss(0, 1) for value in self.embeddings[token_id]]
        return True

    def get_stats(self):
        return {
            'interactions': len(self.interactions),
            'learning_entries': len(self.learning_history),
            'vocab_size': self.vocab_size,
            'embedding_dim': self.embedding_dim,
            'model_version': self.model_version,
            'active_tokens': len(self.token_map)
        }

    def save_model(self, path='models/neural_mind_model.json'):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        data = {
            'vocab_size': self.vocab_size,
            'embedding_dim': self.embedding_dim,
            'interactions': self.interactions[-100:],
            'learning_history': self.learning_history[-100:],
            'token_map': self.token_map,
            'reverse_token_map': self.reverse_token_map,
            'model_version': self.model_version,
            'timestamp': datetime.now().isoformat()
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        return True

    def load_model(self, path='models/neural_mind_model.json'):
        if not os.path.exists(path):
            return False
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.interactions = data.get('interactions', [])
        self.learning_history = data.get('learning_history', [])
        self.token_map = data.get('token_map', self.token_map)
        self.reverse_token_map = data.get('reverse_token_map', self.reverse_token_map)
        self.model_version = data.get('model_version', self.model_version)
        self.next_token_id = max([k for k in self.reverse_token_map.keys() if isinstance(k, int)] + [2]) + 1
        return True
