"""Core Neural Network Model - NeuralMind AI"""
import hashlib
import json
import os
import random
import re
import math
from datetime import datetime

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None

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

    CHROMA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'chroma')
    CHROMA_COLLECTION_NAME = 'neuralmind_seed'
    CHROMA_DISTANCE_THRESHOLD = 0.9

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
        self.seed_data = []
        self.seed_responses = {}
        self.chroma_enabled = self._init_chroma_store()
        self._load_seed_data()
        self._train_seed_data()
        if self.chroma_enabled:
            self._import_seed_data_to_chroma()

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

        seed_response = self._find_seed_response(prompt)
        if seed_response:
            self._log_interaction(prompt, seed_response)
            return seed_response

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

    def _find_seed_response(self, prompt):
        normalized = prompt.strip().lower()
        if normalized in self.seed_responses:
            return self.seed_responses[normalized]

        prompt_tokens = set(self.tokenize(prompt))
        best_score = 0
        best_response = None
        for example in self.seed_data:
            example_tokens = set(self.tokenize(example.get('prompt', '')))
            if not example_tokens:
                continue
            score = len(prompt_tokens.intersection(example_tokens))
            if score > best_score:
                best_score = score
                best_response = example.get('response')
        if best_score >= 3:
            return best_response

        if self.chroma_enabled:
            chroma_response = self._query_chroma_response(prompt)
            if chroma_response:
                return chroma_response

        return None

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

    def _load_seed_data(self):
        seed_path = os.path.join(os.path.dirname(__file__), 'seed_data.json')
        if not os.path.exists(seed_path):
            return
        with open(seed_path, 'r', encoding='utf-8') as f:
            self.seed_data = json.load(f)
        for example in self.seed_data:
            prompt = example.get('prompt', '').strip()
            response = example.get('response', '').strip()
            if prompt and response:
                self.seed_responses[prompt.lower()] = response

    def _init_chroma_store(self):
        if chromadb is None:
            return False
        try:
            os.makedirs(self.CHROMA_DIR, exist_ok=True)
            settings = Settings(persist_directory=self.CHROMA_DIR, is_persistent=True)
            self.chroma_client = chromadb.Client(settings)
            self.seed_collection = self.chroma_client.get_or_create_collection(
                name=self.CHROMA_COLLECTION_NAME,
                metadata={'source': 'neuralmind'},
            )
            return True
        except Exception:
            self.chroma_client = None
            self.seed_collection = None
            return False

    def _embed_text(self, text):
        tokens = self.tokenize(text)
        if not tokens:
            return [0.0] * self.embedding_dim
        vector = [0.0] * self.embedding_dim
        for token in tokens:
            if 0 <= token < len(self.embeddings):
                token_vector = self.embeddings[token]
                vector = [value + token_vector[i] for i, value in enumerate(vector)]
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def _example_id(self, prompt):
        return hashlib.sha256(prompt.strip().lower().encode('utf-8')).hexdigest()

    def _collection_has_id(self, item_id):
        if not getattr(self, 'seed_collection', None):
            return False
        try:
            data = self.seed_collection.get(ids=[item_id])
            return bool(data and data.get('ids') and data['ids'][0])
        except Exception:
            return False

    def _import_seed_data_to_chroma(self):
        if not self.chroma_enabled or not self.seed_data:
            return 0
        imported = 0
        for example in self.seed_data:
            prompt = example.get('prompt', '').strip()
            response = example.get('response', '').strip()
            if not prompt or not response:
                continue
            item_id = self._example_id(prompt)
            embedding = self._embed_text(prompt)
            try:
                if self._collection_has_id(item_id):
                    self.seed_collection.delete(ids=[item_id])
                self.seed_collection.add(
                    ids=[item_id],
                    documents=[prompt],
                    metadatas=[{'response': response, 'source': 'seed'}],
                    embeddings=[embedding]
                )
                imported += 1
            except Exception:
                continue
        return imported

    def _store_learning_example(self, prompt, response):
        if not self.chroma_enabled or not getattr(self, 'seed_collection', None):
            return False
        item_id = self._example_id(prompt + response)
        if self._collection_has_id(item_id):
            return False
        embedding = self._embed_text(prompt)
        try:
            self.seed_collection.add(
                ids=[item_id],
                documents=[prompt],
                metadatas=[{'response': response, 'source': 'learning'}],
                embeddings=[embedding]
            )
            return True
        except Exception:
            return False

    def _query_chroma_response(self, prompt):
        if not self.chroma_enabled or not getattr(self, 'seed_collection', None):
            return None
        embedding = self._embed_text(prompt)
        try:
            result = self.seed_collection.query(
                query_embeddings=[embedding],
                n_results=1,
                include=['metadatas', 'documents', 'distances']
            )
            if not result or not result.get('metadatas'):
                return None
            metadatas = result['metadatas'][0]
            distances = result.get('distances', [[None]])[0]
            if not metadatas or distances is None or distances[0] is None:
                return None
            if distances[0] > self.CHROMA_DISTANCE_THRESHOLD:
                return None
            metadata = metadatas[0]
            return metadata.get('response')
        except Exception:
            return None

    def _train_seed_data(self):
        for example in self.seed_data:
            prompt = example.get('prompt', '')
            response = example.get('response', '')
            if not prompt or not response:
                continue
            prompt_tokens = self.tokenize(prompt)
            response_tokens = self.tokenize(response)
            for token_id in prompt_tokens + response_tokens:
                if 0 <= token_id < self.vocab_size:
                    self.embeddings[token_id] = [
                        value + 0.005 * random.gauss(0, 1)
                        for value in self.embeddings[token_id]
                    ]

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
            if self.chroma_enabled:
                self._store_learning_example(prompt, response)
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
