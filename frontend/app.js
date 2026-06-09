const API_BASE = 'http://localhost:5000';
let latestInteraction = null;

const elements = {
  healthStatus: document.getElementById('healthStatus'),
  modelVersion: document.getElementById('modelVersion'),
  interactionCount: document.getElementById('interactionCount'),
  averageFeedback: document.getElementById('averageFeedback'),
  threatPulse: document.getElementById('threatPulse'),
  learningConfidence: document.getElementById('learningConfidence'),
  tokenUsage: document.getElementById('tokenUsage'),
  activityList: document.getElementById('activityList'),
  chatLog: document.getElementById('chatLog'),
  promptInput: document.getElementById('promptInput'),
  refreshButton: document.getElementById('refreshButton'),
  saveButton: document.getElementById('saveButton'),
  thumbUp: document.getElementById('thumbUp'),
  thumbDown: document.getElementById('thumbDown')
};

function appendChat(role, text) {
  const message = document.createElement('div');
  message.className = `chat-message ${role}`;
  message.innerHTML = `
    <span class="message-role">${role === 'user' ? 'Operator' : 'NeuralMind AI'}</span>
    <div class="message-text">${text}</div>
  `;
  elements.chatLog.appendChild(message);
  elements.chatLog.scrollTop = elements.chatLog.scrollHeight;
}

async function fetchJson(path, options) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || 'Request failed');
  }
  return data;
}

async function refreshDashboard() {
  try {
    const [health, stats, interactions] = await Promise.all([
      fetchJson('/api/health'),
      fetchJson('/api/stats'),
      fetchJson('/api/interactions')
    ]);

    elements.healthStatus.textContent = health.status;
    elements.modelVersion.textContent = health.version;
    elements.interactionCount.textContent = stats.database_stats.total_interactions;
    elements.averageFeedback.textContent = stats.database_stats.average_feedback.toFixed(2);

    const threatScore = Math.min(100, Math.max(12, 100 - stats.database_stats.average_feedback * 10));
    const learningScore = Math.min(100, Math.max(26, stats.model_stats.learning_entries * 4));
    const tokenScore = Math.min(100, Math.max(18, stats.model_stats.active_tokens / 100));

    elements.threatPulse.style.width = `${threatScore}%`;
    elements.learningConfidence.style.width = `${learningScore}%`;
    elements.tokenUsage.style.width = `${tokenScore}%`;

    elements.activityList.innerHTML = '';
    interactions.interactions.slice(0, 8).forEach(entry => {
      const item = document.createElement('div');
      item.className = 'activity-item';
      item.innerHTML = `
        <span>${new Date(entry.timestamp).toLocaleString()}</span>
        <strong>${entry.prompt}</strong>
        <span>${entry.response.slice(0, 88)}${entry.response.length > 88 ? '...' : ''}</span>
      `;
      elements.activityList.appendChild(item);
    });
  } catch (error) {
    elements.healthStatus.textContent = 'offline';
    elements.modelVersion.textContent = 'unknown';
    console.error('Dashboard refresh failed', error);
  }
}

async function submitPrompt(event) {
  event.preventDefault();
  const prompt = elements.promptInput.value.trim();
  if (!prompt) return;

  appendChat('user', prompt);
  elements.promptInput.value = '';
  appendChat('ai', 'Analyzing prompt and generating secure response...');

  try {
    const data = await fetchJson('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, max_tokens: 120, temperature: 0.72, user_id: 'operator-ui' })
    });

    latestInteraction = data;
    elements.chatLog.lastElementChild.querySelector('.message-text').textContent = data.response;
    await refreshDashboard();
  } catch (error) {
    elements.chatLog.lastElementChild.querySelector('.message-text').textContent = `Error: ${error.message}`;
  }
}

async function submitFeedback(value) {
  if (!latestInteraction) {
    appendChat('ai', 'Please send a prompt before sending feedback.');
    return;
  }

  try {
    await fetchJson('/api/learn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        interaction_id: latestInteraction.interaction_id,
        prompt: latestInteraction.prompt,
        response: latestInteraction.response,
        feedback: value
      })
    });
    appendChat('ai', value === 1 ? 'Feedback accepted. Model reinforcement complete.' : 'Feedback noted. Learning pipeline updated.' );
    await refreshDashboard();
  } catch (error) {
    appendChat('ai', `Feedback failed: ${error.message}`);
  }
}

async function saveModel() {
  try {
    const result = await fetchJson('/api/save', { method: 'POST' });
    appendChat('ai', `Model saved successfully. Path: ${result.path}`);
  } catch (error) {
    appendChat('ai', `Save failed: ${error.message}`);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  document.getElementById('chatForm').addEventListener('submit', submitPrompt);
  elements.refreshButton.addEventListener('click', refreshDashboard);
  elements.saveButton.addEventListener('click', saveModel);
  elements.thumbUp.addEventListener('click', () => submitFeedback(1.0));
  elements.thumbDown.addEventListener('click', () => submitFeedback(0.1));
  refreshDashboard();
});
