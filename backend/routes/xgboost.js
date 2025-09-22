// backend/routes/xgboost.js
const express = require('express');
const router = express.Router();
const { spawn } = require('child_process');
const path = require('path');

const PYTHON_CMD = process.env.PYTHON_CMD || 'python'; // adjust if needed
const SCRIPT_PATH = path.join(__dirname, '..', 'predict_cli.py');

router.post('/predict', async (req, res) => {
  try {
    const payload = req.body || {};

    const py = spawn(PYTHON_CMD, [SCRIPT_PATH], { stdio: ['pipe', 'pipe', 'pipe'] });

    let stdout = '';
    let stderr = '';
    let killed = false;

    // timeout to avoid hanging processes
    const TIMEOUT_MS = Number(process.env.PREDICT_TIMEOUT_MS || 20000);
    const killTimer = setTimeout(() => {
      killed = true;
      py.kill('SIGKILL');
    }, TIMEOUT_MS);

    py.stdout.on('data', (data) => { stdout += data.toString(); });
    py.stderr.on('data', (data) => { stderr += data.toString(); });

    py.on('close', (code) => {
      clearTimeout(killTimer);
      if (killed) return res.status(500).json({ error: 'Prediction timed out' });

      if (code !== 0) {
        // try parse JSON error
        try {
          const parsed = JSON.parse(stdout || '{}');
          return res.status(500).json(parsed);
        } catch (e) {
          return res.status(500).json({ error: 'Prediction failed', details: stderr || stdout });
        }
      }

      // parse successful JSON output (last JSON-like line)
      try {
        const lastLine = stdout.trim().split('\n').reverse().find(l => l.trim().startsWith('{'));
        if (!lastLine) return res.status(500).json({ error: 'Invalid prediction output' });
        const parsed = JSON.parse(lastLine);
        return res.json(parsed);
      } catch (e) {
        return res.status(500).json({ error: 'Failed parsing prediction output', details: e.message });
      }
    });

    // write input to python stdin
    py.stdin.write(JSON.stringify(payload));
    py.stdin.end();

  } catch (err) {
    console.error('xgboost route error:', err);
    res.status(500).json({ error: err.message || 'Server error' });
  }
});

module.exports = router;
