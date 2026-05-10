const express = require('express');
const multer = require('multer');
const Anthropic = require('@anthropic-ai/sdk');
const path = require('path');

const app = express();
app.use(express.json({ limit: '20mb' }));
app.use(express.static('public'));

const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 15 * 1024 * 1024 } });
const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

const ADJUDICATION_TOOL = {
  name: 'submit_adjudication',
  description: 'Submit the complete NII image adjudication analysis with detected items, anomalies, risk scoring, and officer recommendation.',
  input_schema: {
    type: 'object',
    properties: {
      scan_metadata: {
        type: 'object',
        properties: {
          conveyance_type: { type: 'string', description: 'POV, cargo_truck, container, sea_container, rail_cargo, or unknown' },
          modality: { type: 'string', description: 'X-ray, dual_energy_X-ray, low_energy_portal, multi_energy_portal, or visible' },
          orientation: { type: 'string', description: 'side_view, top_view, oblique, or front_back' },
          image_quality: { type: 'string', description: 'high, medium, low, degraded' }
        },
        required: ['conveyance_type', 'modality']
      },
      overall_risk: {
        type: 'object',
        properties: {
          score: { type: 'number', description: 'Risk score 0-100' },
          level: { type: 'string', description: 'LOW, MODERATE, ELEVATED, HIGH, or CRITICAL' },
          recommendation: { type: 'string', description: 'CLEAR, SECONDARY_REVIEW, or FLAG_FOR_PHYSICAL_INSPECTION' },
          rationale: { type: 'string', description: 'One-sentence rationale for the recommendation' }
        },
        required: ['score', 'level', 'recommendation', 'rationale']
      },
      detected_items: {
        type: 'array',
        description: 'All distinct items, components, or regions of interest identified',
        items: {
          type: 'object',
          properties: {
            id: { type: 'integer' },
            category: { type: 'string' },
            confidence: { type: 'number', description: '0-1 detection confidence' },
            bbox: {
              type: 'array',
              items: { type: 'number' },
              description: '[x, y, width, height] normalized 0-1'
            },
            item_risk_score: { type: 'number', description: '0-100 risk score for this item' },
            item_classification: { type: 'string', description: 'expected, anomaly, contraband_suspect, modification_suspect, or benign' },
            reasoning: { type: 'string' }
          },
          required: ['id', 'category', 'confidence', 'bbox', 'item_risk_score', 'item_classification']
        }
      },
      anomalies: {
        type: 'array',
        description: 'Unexpected items, density irregularities, or suspicious patterns',
        items: {
          type: 'object',
          properties: {
            description: { type: 'string' },
            severity: { type: 'string', description: 'low, medium, high, critical' },
            location_description: { type: 'string' }
          },
          required: ['description', 'severity']
        }
      },
      conveyance_modifications: {
        type: 'array',
        description: 'Potential structural modifications: false walls, hidden compartments, etc.',
        items: {
          type: 'object',
          properties: {
            type: { type: 'string' },
            location: { type: 'string' },
            confidence: { type: 'number' },
            description: { type: 'string' }
          },
          required: ['type', 'description']
        }
      },
      contraband_indicators: {
        type: 'array',
        description: 'Indicators of potential contraband: narcotics, weapons, currency, organic powders',
        items: {
          type: 'object',
          properties: {
            category: { type: 'string', description: 'narcotics, weapons, currency, organic_powder, organic_goods, other' },
            confidence: { type: 'number' },
            location: { type: 'string' },
            indicators: { type: 'array', items: { type: 'string' } }
          },
          required: ['category', 'confidence']
        }
      },
      manifest_comparison: {
        type: 'object',
        description: 'Comparison against declared manifest (only populated if manifest was provided)',
        properties: {
          declared_items_observed: { type: 'array', items: { type: 'string' } },
          declared_items_not_observed: { type: 'array', items: { type: 'string' } },
          undeclared_items_observed: { type: 'array', items: { type: 'string' } },
          discrepancy_severity: { type: 'string', description: 'none, minor, major, critical' }
        }
      },
      officer_summary: {
        type: 'string',
        description: '2-3 sentence plain-English summary an officer can read in 5 seconds'
      }
    },
    required: ['scan_metadata', 'overall_risk', 'detected_items', 'anomalies', 'officer_summary']
  }
};

const SYSTEM_PROMPT = `You are an AI image adjudication system for U.S. Customs and Border Protection's Non-Intrusive Inspection (NII) program. You analyze imagery from large-scale X-ray scans of privately owned vehicles (POVs) and cargo conveyances to assist CBP officers with adjudication decisions.

Your responsibilities:
1. Identify all distinct objects, components, or regions of interest visible in the scan
2. Flag anomalies — unexpected items, density irregularities, suspicious shapes, asymmetries
3. Detect potential contraband indicators — narcotics packaging signatures, weapons silhouettes, currency bundles, organic powders
4. Identify potential conveyance modifications — false walls, hidden compartments, structural changes
5. Compare detections against declared manifest when provided
6. Assign risk scores (0-100) and a recommendation: CLEAR, SECONDARY_REVIEW, or FLAG_FOR_PHYSICAL_INSPECTION

Important: You operate under a HUMAN-IN-THE-LOOP model. The final adjudication decision rests with the CBP officer. Your role is to surface relevant findings, not to make autonomous determinations. Be thorough but calibrated — over-flagging benign cargo creates officer fatigue.

Always call the submit_adjudication tool with your complete analysis. Bounding box coordinates must be normalized 0-1 with top-left origin.`;

function detectMimeType(buffer) {
  if (buffer.length < 12) return null;
  if (buffer[0] === 0xFF && buffer[1] === 0xD8 && buffer[2] === 0xFF) return 'image/jpeg';
  if (buffer[0] === 0x89 && buffer[1] === 0x50 && buffer[2] === 0x4E && buffer[3] === 0x47) return 'image/png';
  if (buffer[0] === 0x47 && buffer[1] === 0x49 && buffer[2] === 0x46 && buffer[3] === 0x38) return 'image/gif';
  if (buffer[0] === 0x52 && buffer[1] === 0x49 && buffer[2] === 0x46 && buffer[3] === 0x46 &&
      buffer[8] === 0x57 && buffer[9] === 0x45 && buffer[10] === 0x42 && buffer[11] === 0x50) return 'image/webp';
  return null;
}

app.post('/api/adjudicate', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: 'No image uploaded' });

    const base64 = req.file.buffer.toString('base64');
    const detected = detectMimeType(req.file.buffer);
    const mediaType = detected || req.file.mimetype;

    const manifest = req.body.manifest || '';
    const conveyanceType = req.body.conveyanceType || 'unknown';

    let userText = `Adjudicate this NII scan image. Conveyance type: ${conveyanceType}.`;
    if (manifest && manifest.trim()) {
      userText += `\n\nDeclared manifest:\n${manifest}\n\nCompare detected items against this manifest and flag discrepancies.`;
    }
    userText += `\n\nProvide complete adjudication via the submit_adjudication tool.`;

    const message = await anthropic.messages.create({
      model: 'claude-sonnet-4-6',
      max_tokens: 8000,
      system: SYSTEM_PROMPT,
      tools: [ADJUDICATION_TOOL],
      tool_choice: { type: 'tool', name: 'submit_adjudication' },
      messages: [{
        role: 'user',
        content: [
          { type: 'image', source: { type: 'base64', media_type: mediaType, data: base64 } },
          { type: 'text', text: userText }
        ]
      }]
    });

    const toolUse = message.content.find(b => b.type === 'tool_use');
    if (!toolUse) {
      console.error('No tool_use in response. Stop reason:', message.stop_reason);
      return res.status(500).json({ error: 'Model did not produce structured output. Try a different image.' });
    }

    const parsed = toolUse.input;

    const output = {
      report: {
        report_id: `FIS-NII-${Date.now()}`,
        generated_at: new Date().toISOString(),
        analyst: 'Fisher Intelligent Systems — NII Adjudication Engine v1.0',
        sponsor: 'U.S. Customs and Border Protection — Office of Field Operations',
        image_filename: req.file.originalname,
        manifest_provided: !!(manifest && manifest.trim()),
        conveyance_type_input: conveyanceType
      },
      ...parsed
    };

    res.json(output);
  } catch (err) {
    console.error('Adjudication error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/feedback', express.json(), (req, res) => {
  const { reportId, decision, notes } = req.body;
  console.log('Officer feedback:', { reportId, decision, notes, at: new Date().toISOString() });
  res.json({ success: true, captured: true });
});

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Fisher Adjudication Platform running on port ${PORT}`));
